"""Archive and restore: no-delete removal with a rollback manifest.

The v0.1 archiver's restore trusted manifest paths verbatim: ``root / entry["to"]``
silently discards ``root`` when ``to`` is absolute, and ``..`` segments walk out
of the vault. A manifest lives in a writable directory, so it is untrusted
input. Every entry path is re-parsed through :class:`NotePath` here, and the
archived side must resolve inside the archive directory.

The other production gap: ``auto-archive`` moved files first and wrote the
manifest afterwards, so a crash between the two produced moves nothing could
roll back. The manifest is written before the moves, in a ``pending`` state, and
finalised afterwards.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ..contracts import ArchiveBatchItem, ArchiveResponse, RestoreResponse
from ..core.atomic import write_atomic
from ..core.audit import AuditLog, audited
from ..core.errors import (
    HashRequired,
    InvalidArguments,
    NoteNotFound,
    PathDenied,
    PrivateDenied,
)
from ..core.hashing import hash_matches
from ..core.locking import FileLock, LockConflictError
from ..core.policy import (
    ARCHIVE_DIRNAME,
    NotePath,
    PrivateNoteError,
    VaultPathError,
)

MANIFEST_SCHEMA_VERSION = 1


@dataclass(slots=True)
class ArchiveService:
    root: Path
    audit: AuditLog
    archive_dirname: str = ARCHIVE_DIRNAME
    review_subdir: str = "Review"
    lock_dir: Path | None = None
    stale_lock_seconds: float = 300.0
    before_move: Callable[[str], None] | None = None

    @property
    def archive_root(self) -> Path:
        return self.root / self.archive_dirname

    @property
    def manifest_root(self) -> Path:
        return self.archive_root / ".manifests"

    # ---------- archive ----------

    def archive(
        self,
        requests: list[dict],
        *,
        dry_run: bool = False,
        category: str = "",
        verbosity: str = "compact",
    ) -> dict:
        with audited(self.audit, "archive", "(batch)") as outcome:
            result = self._archive_impl(
                requests,
                dry_run=dry_run,
                category=category,
                outcome=outcome,
                verbosity=verbosity,
            )
            return result

    def _archive_impl(
        self,
        requests: list[dict],
        *,
        dry_run: bool,
        category: str,
        outcome: dict,
        verbosity: str = "compact",
    ) -> dict:
        if not requests:
            raise InvalidArguments("notes[] is required", "Pass at least one note with its hash")
        results: list[dict] = []
        planned: list[dict] = []

        for request in requests:
            note = str(request.get("note", ""))
            expected = request.get("hash")
            try:
                if not expected:
                    # Archiving is a mutation: the hash is what proves the caller
                    # saw the content it is about to remove from the live tree.
                    # The production archiver treated it as optional, so a
                    # caller could archive a file it had never read.
                    raise HashRequired()
                path = self._existing(note)
                category_name = str(request.get("category") or category or "manual")
                if path.key.startswith(NotePath.fold(f"{self.archive_dirname}/")):
                    raise InvalidArguments("note is already inside the archive area")
                destination = self._destination(path, category_name)
                actual_digest = self._digest(path.absolute)
                # Re-verify immediately before planning; strict check runs inside the lock.
                if not hash_matches(actual_digest, expected):
                    results.append(
                        {
                            "note": note,
                            "status": "skipped",
                            "reason": "hash_conflict",
                        }
                    )
                    continue
                entry = {
                    "from": path.rel,
                    "to": destination.relative_to(self.root).as_posix(),
                    # Always store full 64-hex SHA-256 in rollback manifests so restore()
                    # and external recovery scripts verify full digests regardless of short wire hash.
                    "hash": actual_digest,
                    "category": category_name,
                }
                if dry_run:
                    results.append(
                        {
                            "note": note,
                            "status": "would_archive",
                            "destination": entry["to"],
                            "category": category_name,
                        }
                    )
                    continue
                planned.append(entry)
            except (
                NoteNotFound,
                InvalidArguments,
                PathDenied,
                PrivateDenied,
                HashRequired,
            ) as error:
                results.append({"note": note, "status": "rejected", "reason": str(error)})

        outcome["requested"] = len(requests)
        outcome["planned"] = len(planned)
        outcome["dry_run"] = dry_run

        if dry_run or not planned:
            return ArchiveResponse(
                dry_run=dry_run,
                archived=0,
                planned=len(planned),
                manifest=None,
                results=results,
            ).model_dump(exclude_unset=True)

        batch_id = f"batch-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid4().hex[:4]}"
        manifest_path = self.manifest_root / f"{batch_id}.json"
        # Written first, in `pending` state: if the process dies mid-move the
        # manifest already names every intended move.
        write_atomic(
            manifest_path,
            json.dumps(
                {
                    "schema_version": MANIFEST_SCHEMA_VERSION,
                    "batch_id": batch_id,
                    "at": datetime.now(timezone.utc).isoformat(),
                    "source": "gateway",
                    "agent": self.audit.agent_label,
                    "state": "pending",
                    "entries": planned,
                    "restores": [],
                },
                ensure_ascii=False,
                indent=2,
            ),
        )

        moved: list[dict] = []
        for entry in planned:
            path = NotePath.parse(self.root, entry["from"])
            try:
                destination = NotePath.parse(self.root, entry["to"])
                if destination.absolute.exists():
                    raise InvalidArguments("archive destination already exists")
                # The lock and the in-lock re-verification are what make the move
                # atomic against a concurrent write. Without them a writer that
                # had already passed its own hash check could re-create the
                # source path right after the move, leaving the note present in
                # both places — archived and alive at once.
                lock = (
                    FileLock(
                        self.lock_dir,
                        path.absolute,
                        relative_name=path.rel,
                        stale_after_seconds=self.stale_lock_seconds,
                    )
                    if self.lock_dir is not None
                    else _null_lock()
                )
                with lock:
                    self._run_before_move(entry["from"])
                    if self._digest(path.absolute) != entry["hash"]:
                        results.append(
                            {
                                "note": entry["from"],
                                "status": "skipped",
                                "reason": "content changed since it was read",
                            }
                        )
                        continue
                    # Destination existence is re-checked under the lock: the
                    # planning-time check ran before any lock was held, so a
                    # concurrent writer could have created the destination in
                    # between, and os.replace would silently overwrite it.
                    if destination.absolute.exists():
                        raise InvalidArguments("archive destination already exists")
                    destination.absolute.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(path.absolute, destination.absolute)
                # os.replace has succeeded: the move is durable whatever happens
                # next, so the entry must reach the manifest. Falling through to
                # the except below on a stat failure wrote an empty manifest for
                # a file already at its destination — no rollback record, and
                # the caller told the move never happened (A37). Size is
                # best-effort metadata: a failed stat records None instead of
                # dropping the entry.
                try:
                    size = destination.absolute.stat().st_size
                except OSError:
                    size = None
                moved.append({**entry, "size": size})
                results.append(
                    {
                        "note": entry["from"],
                        "status": "archived",
                        "destination": entry["to"],
                    }
                )
            except (OSError, InvalidArguments, VaultPathError, LockConflictError) as error:
                results.append({"note": entry["from"], "status": "skipped", "reason": str(error)})

        _rewrite_manifest(
            manifest_path,
            state="complete" if moved else "empty",
            entries=moved,
        )
        outcome["batch_id"] = batch_id
        outcome["archived"] = len(moved)
        resp_fields: dict = {
            "dry_run": False,
            "archived": len(moved),
            "manifest": batch_id,
            "results": results,
        }
        if verbosity == "full":
            resp_fields["rollback"] = f"restore(batch_id='{batch_id}')"
        return ArchiveResponse(**resp_fields).model_dump(exclude_unset=True)

    # ---------- restore ----------

    def restore(
        self, batch_id: str = "latest", *, dry_run: bool = False, only: str | None = None
    ) -> dict:
        with audited(self.audit, "restore", batch_id) as outcome:
            return self._restore_impl(batch_id, dry_run=dry_run, only=only, outcome=outcome)

    def _restore_impl(
        self,
        batch_id: str,
        *,
        dry_run: bool,
        only: str | None,
        outcome: dict,
    ) -> dict:
        manifest_path = self._resolve_manifest(batch_id)
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            # A truncated or corrupt manifest cannot be rolled back safely, and
            # a bare JSONDecodeError here escaped as an unhandled crash while
            # list_batches hid the very same file (A35): discovery said nothing
            # and restore exploded. Both sides now surface the same refusal,
            # naming the file, with a recovery instruction. ValueError covers
            # JSONDecodeError and undecodable bytes alike. The message is
            # MCP-visible and the manifest is untrusted input, so the
            # parenthetical carries only the exception type name plus the same
            # bounded summary list_batches uses — str(OSError) embeds the
            # absolute file path and str(UnicodeDecodeError) quotes bytes from
            # the file itself; raw exception text never crosses the boundary.
            raise InvalidArguments(
                f"Archive manifest is unreadable: {manifest_path.name}"
                f" ({_manifest_error_field(error)})",
                "Inspect or repair the manifest file under 98_Archive/.manifests;"
                " an unparseable manifest cannot be rolled back automatically",
            ) from error
        # The Node auto-archiver's manifests carry no schema_version at all.
        # Requiring the stamp refused every one of them — the nightly job
        # archived, and the no-delete guarantee's rollback half silently died
        # (10 of 10 live manifests were un-restorable). An absent stamp means
        # the legacy shape, which is identical here: entries are {from, to,
        # hash}, and both sides are re-validated as untrusted regardless.
        # The gate guards *interpretation*: a stamp from an unknown future
        # format is still refused.
        schema_version = manifest.get("schema_version", MANIFEST_SCHEMA_VERSION)
        if schema_version != MANIFEST_SCHEMA_VERSION:
            raise InvalidArguments(
                f"Unsupported manifest schema_version: {schema_version}",
                "Manifests from an older gateway cannot be restored safely",
            )
        already = {
            note
            for restore in manifest.get("restores", [])
            for note in restore.get("notes", [])
        }
        results: list[dict] = []
        restored: list[str] = []

        for entry in manifest.get("entries", []):
            source_raw = entry.get("from")
            archive_raw = entry.get("to")
            if only and only not in str(source_raw) + str(archive_raw):
                continue
            try:
                # Both sides are untrusted: a manifest is a file on disk that any
                # process with vault access could have written.
                if not NotePath.is_manifest_safe(source_raw) or not NotePath.is_manifest_safe(
                    archive_raw
                ):
                    raise PathDenied("manifest entry is not a vault-relative path")
                original = NotePath.parse(self.root, str(source_raw))
                archived = NotePath.parse(self.root, str(archive_raw))
                # A restore writes the original path back, so the destination
                # obeys the same writability rule as any other write. Without
                # this, a crafted manifest could place a file inside 95_Private
                # using nothing but the gateway's own tools — the private zone
                # was unreadable but still writable through this side door.
                # PRIVATE_DENY so the privacy boundary is recognizable by the
                # same stable code as every other private-zone refusal.
                try:
                    original.assert_writable()
                except PrivateNoteError as error:
                    raise PrivateDenied(
                        "restore destination is inside a non-writable zone"
                    ) from error
                archive_prefix = NotePath.fold(f"{self.archive_dirname}/")
                if not archived.key.startswith(archive_prefix):
                    raise PathDenied("archived path is outside the archive directory")
                if original.key.startswith(archive_prefix):
                    raise PathDenied("restore destination is inside the archive")
                if original.rel in already:
                    results.append(
                        {"note": original.rel, "status": "skipped", "reason": "already restored"}
                    )
                    continue
                if not archived.absolute.exists():
                    results.append(
                        {"note": original.rel, "status": "skipped", "reason": "archived file missing"}
                    )
                    continue
                expected = entry.get("hash")
                if expected and self._digest(archived.absolute) != expected:
                    results.append(
                        {
                            "note": original.rel,
                            "status": "skipped",
                            "reason": "archived content changed after archiving",
                        }
                    )
                    continue
                if original.absolute.exists():
                    results.append(
                        {"note": original.rel, "status": "skipped", "reason": "original path occupied"}
                    )
                    continue
                if dry_run:
                    results.append({"note": original.rel, "status": "would_restore"})
                    continue
                # The occupied-path check above ran before any lock was held;
                # between it and the replace a concurrent writer could have
                # created the original path, and the restore would clobber it.
                # Both the re-check and the move now run under the path's lock.
                lock = (
                    FileLock(
                        self.lock_dir,
                        original.absolute,
                        relative_name=original.rel,
                        stale_after_seconds=self.stale_lock_seconds,
                    )
                    if self.lock_dir is not None
                    else _null_lock()
                )
                with lock:
                    self._run_before_move(original.rel)
                    if original.absolute.exists():
                        results.append(
                            {
                                "note": original.rel,
                                "status": "skipped",
                                "reason": "original path occupied",
                            }
                        )
                        continue
                    original.absolute.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(archived.absolute, original.absolute)
                restored.append(original.rel)
                results.append({"note": original.rel, "status": "restored"})
            except (VaultPathError, PathDenied, PrivateDenied) as error:
                # Policy refusals (untrusted manifest shapes, out-of-bounds
                # paths, private destinations) are rejections, matching
                # archive()'s vocabulary: a caller that learned "rejected =
                # the request itself is unacceptable, skipped = the content or
                # the moment made us pass" on archive() must not unlearn it on
                # restore().
                results.append(
                    {"note": str(source_raw), "status": "rejected", "reason": str(error)}
                )
            except (OSError, LockConflictError) as error:
                results.append(
                    {"note": str(source_raw), "status": "skipped", "reason": str(error)}
                )

        if restored and not dry_run:
            manifest.setdefault("restores", []).append(
                {
                    "at": datetime.now(timezone.utc).isoformat(),
                    "count": len(restored),
                    "notes": restored,
                }
            )
            write_atomic(
                manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2)
            )
        batch_id = manifest.get("batch_id")
        if batch_id is not None and not isinstance(batch_id, str):
            # The id is echoed metadata, never a driver of the restore, but it
            # feeds a str-typed contract: a wrong-typed id used to raise the
            # contract's ValidationError here — after every os.replace had
            # already landed, telling the caller a finished restore failed.
            # Coerce, so a completed restore reports itself as completed.
            batch_id = str(batch_id)
        outcome["batch_id"] = batch_id
        outcome["restored"] = len(restored)
        outcome["dry_run"] = dry_run
        return RestoreResponse(
            batch_id=batch_id,
            dry_run=dry_run,
            restored=len(restored),
            results=results,
        ).model_dump(exclude_unset=True)

    # ---------- manifest listing ----------

    def list_batches(self, limit: int = 30) -> list[dict]:
        if not self.manifest_root.exists():
            return []
        batches: list[dict] = []
        for file in sorted(self.manifest_root.glob("batch-*.json"), reverse=True)[:limit]:
            try:
                manifest = json.loads(file.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                # Discovery must not hide what restore refuses: an unreadable
                # manifest is exactly the batch that cannot be rolled back, so
                # it surfaces as a placeholder instead of a silent skip (A35).
                # The error text is MCP-visible and the manifest is untrusted
                # input: str(OSError) embeds the absolute file path and
                # str(UnicodeDecodeError) quotes bytes from the very file it
                # failed to read. Only the type name plus a structural summary
                # (no content, no paths) may cross the boundary.
                batches.append(
                    {
                        "batch_id": file.stem,
                        "at": None,
                        "state": "unreadable",
                        "entries": 0,
                        "restored": 0,
                        "error": _manifest_error_field(error),
                    }
                )
                continue
            try:
                info = {
                    "batch_id": manifest.get("batch_id", file.stem),
                    "at": manifest.get("at"),
                    "state": manifest.get("state"),
                    "entries": len(manifest.get("entries", [])),
                    "restored": sum(
                        item.get("count", 0) for item in manifest.get("restores", [])
                    ),
                }
                # The contract is the guard: a manifest that parses can still
                # carry wrong-typed fields (at=5, restores="x"), and those
                # used to escape to the registry's ArchiveBatchItem validation
                # as an opaque tool error — one poisoned manifest killing the
                # whole listing. ValidationError subclasses ValueError, so the
                # same except arm covers the builtin len/sum failures too.
                ArchiveBatchItem.model_validate(info)
            except (TypeError, AttributeError, ValueError) as error:
                # Field-level sibling of the parse guard above: same A35
                # rule, a batch that cannot be described surfaces as a
                # placeholder instead of taking discovery down with it.
                batches.append(
                    {
                        "batch_id": file.stem,
                        "at": None,
                        "state": "malformed",
                        "entries": 0,
                        "restored": 0,
                        "error": _manifest_error_field(error),
                    }
                )
                continue
            batches.append(info)
        return batches

    # ---------- helpers ----------

    def _run_before_move(self, rel: str) -> None:
        """Deterministic seam for the in-lock re-verification races.

        Runs inside the path lock, immediately before the re-checks that make
        the move atomic against a concurrent writer. Production leaves it
        unset; tests use it to *play* the concurrent writer (rewrite the
        source, create the destination, raise) instead of betting on thread
        scheduling to hit the window between plan and move.
        """
        if self.before_move is not None:
            self.before_move(rel)

    def _resolve_manifest(self, batch_id: str) -> Path:
        if not self.manifest_root.exists():
            raise InvalidArguments("No archive manifests exist yet")
        if batch_id == "latest":
            candidates = sorted(self.manifest_root.glob("batch-*.json"), reverse=True)
            if not candidates:
                raise InvalidArguments("No archive manifests exist yet")
            return candidates[0]
        # The id is an identifier, not a path: reject anything that could escape.
        if "/" in batch_id or "\\" in batch_id or ".." in batch_id:
            raise InvalidArguments("batch_id must be a plain identifier")
        candidate = self.manifest_root / f"{batch_id}.json"
        if not candidate.exists():
            raise InvalidArguments(f"Batch not found: {batch_id}")
        return candidate

    def _existing(self, note: str) -> NotePath:
        try:
            path = NotePath.parse(self.root, note)
        except VaultPathError as error:
            raise PathDenied(str(error)) from error
        # Zone before existence, and the refusal carries the PRIVATE_DENY
        # contract — the same refusal note_read gives. A private path must be
        # refused as private (never reported as missing, which would confirm
        # whether a file exists), and a caller must be able to recognize the
        # privacy boundary by the stable code on every tool, not just note_read.
        try:
            path.assert_readable()
        except PrivateNoteError as error:
            raise PrivateDenied() from error
        if not path.absolute.exists():
            raise NoteNotFound(note)
        return path

    def _destination(self, path: NotePath, category: str) -> Path:
        safe_category = Path(category).name or "manual"
        destination = self.archive_root / self.review_subdir / safe_category / Path(path.rel).name
        if destination.exists():
            stem, suffix = destination.stem, destination.suffix
            destination = destination.with_name(
                f"{stem}-{self._digest(path.absolute)[:10]}{suffix}"
            )
        return destination

    @staticmethod
    def _digest(file: Path) -> str:
        import hashlib

        return hashlib.sha256(file.read_bytes()).hexdigest()


def _null_lock():
    """A no-op context manager for callers that did not pass a lock directory.

    Services built without one (unit tests, one-shot CLI use) must not silently
    lose the in-lock re-verification, so the check still runs; only the
    cross-process mutex is absent."""

    class _Null:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    return _Null()


def _rewrite_manifest(path: Path, *, state: str, entries: list[dict]) -> None:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["state"] = state
    manifest["entries"] = entries
    manifest["finalised_at"] = datetime.now(timezone.utc).isoformat()
    write_atomic(path, json.dumps(manifest, ensure_ascii=False, indent=2))


def _manifest_error_field(error: Exception) -> str:
    """Type name plus a bounded, content-free summary for an unreadable manifest.

    This string is MCP-visible (list_batches' ``error`` field) while the
    manifest it describes is untrusted input: ``str(OSError)`` embeds the
    absolute file path, and ``str(UnicodeDecodeError)`` quotes the offending
    bytes from the very file it failed to read. Only the exception type name
    and structural position information are reported — never content, never
    paths.
    """
    name = type(error).__name__
    if isinstance(error, json.JSONDecodeError):
        return f"{name}: line {error.lineno} column {error.colno} (char {error.pos})"
    if isinstance(error, UnicodeDecodeError):
        return f"{name}: {error.reason} (bytes {error.start}-{error.end})"
    if isinstance(error, OSError):
        summary = f"errno {error.errno}"
        if error.strerror:
            summary = f"{summary}: {error.strerror}"
        return f"{name}: {summary}"
    return name
