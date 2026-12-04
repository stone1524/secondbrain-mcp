"""Notes service: read, list, create, append, patch, metadata, move.

Every mutation follows the same shape so the safety properties cannot drift
apart again:

1. resolve + zone check through :class:`NotePath` (the only containment decision);
2. audit ``intent`` before the lock;
3. acquire the ownership-tokened lock;
4. re-verify ``expected_hash`` *inside* the lock (the read that produced it was
   unlocked, so it is a snapshot, not a guarantee);
5. mutate with an atomic write;
6. audit ``outcome`` with ``ok`` or an error code.

``expected_hash`` is required for every mutation. Making it optional — as the
production gateway did — meant a caller could opt out of optimistic concurrency
entirely by simply omitting the argument.
"""

from __future__ import annotations

import errno
import json
import os
import re
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..contracts import (
    NoteAppendResponse,
    NoteCreateResponse,
    NoteListResponse,
    NoteMetaResponse,
    NoteMoveResponse,
    NotePatchResponse,
    NoteReadResponse,
)
from ..core.atomic import write_atomic
from ..core.audit import AuditLog, audited
from ..core.errors import (
    GatewayError,
    HashConflict,
    HashRequired,
    InvalidArguments,
    NoteNotFound,
    PathDenied,
    PrivateDenied,
)
from ..core.hashing import hash_matches, sha256_bytes, sha256_text, short_hash
from ..core.locking import FileLock, LockConflictError
from ..core.policy import NotePath, PrivateNoteError, VaultPathError, read_allowed
from ..index.graph import (
    extract_outline,
    extract_section,
    extract_tags,
    load_tags_map,
    parse_frontmatter,
    resolve_note_links_from_vault,
)

ALLOWED_READ_FIELDS = frozenset({"hash", "content", "outline", "frontmatter", "links"})

MARKDOWN_SUFFIX = ".md"
METADATA_FIELDS = frozenset(
    {
        "type",
        "status",
        "tags",
        "updated_at",
        "agent_generated",
        "confidence",
        "state",
        "last_verified",
        "domain",
        "entities",
        "supersedes",
        "relates_to",
    }
)
UNTRUSTED = "untrusted_note"
# Windows cannot materialize a single path component longer than 255 UTF-16
# code units; the refusal arrives as a raw OSError at the os.open/os.replace
# call, and dispatch() only catches GatewayError — so an overlong filename
# used to reach the wire as the SDK's opaque "Error executing tool" instead
# of a structured refusal the caller could act on.
MAX_COMPONENT_UTF16_UNITS = 255


def assert_component_lengths(rel: str) -> None:
    """Refuse any vault-relative component over the per-component limit.

    The count is in UTF-16 units, not Python code points: 128 astral
    characters are 256 units and exactly as unaddressable as 300 ASCII ones.
    """
    for component in rel.split("/"):
        units = len(component) + sum(1 for char in component if ord(char) > 0xFFFF)
        if units > MAX_COMPONENT_UTF16_UNITS:
            raise InvalidArguments(
                f"Path component '{component[:64]}' is {units} UTF-16 units, over "
                f"the {MAX_COMPONENT_UTF16_UNITS}-unit per-component limit",
                f"Shorten the name so every path component stays within "
                f"{MAX_COMPONENT_UTF16_UNITS} UTF-16 units",
            )


def utf16_truncate(text: str, max_units: int) -> str:
    """Cut ``text`` so it fits ``max_units`` UTF-16 units, never splitting a pair.

    The cut is char-boundary-aware because a lone surrogate in a filename raises
    UnicodeEncodeError at the os call; an astral character is 2 units, an ASCII
    one 1.
    """
    units = 0
    for position, char in enumerate(text):
        units += 2 if ord(char) > 0xFFFF else 1
        if units > max_units:
            return text[:position]
    return text


def read_preserving_newlines(path: Path) -> str:
    """Read text without newline translation.

    ``Path.read_text`` normalizes CRLF to LF, while a hash computed over the raw
    bytes does not — so a note read as text and hashed as bytes yields two
    different, equally plausible hash values. Every hash-relevant read goes
    through here so the two always agree.
    """
    with open(path, encoding="utf-8", newline="") as stream:
        return stream.read()


@dataclass(slots=True)
class NoteService:
    root: Path
    inbox_folders: tuple[str, ...]
    lock_dir: Path
    audit: AuditLog
    stale_lock_seconds: float = 300.0
    rag_db: Path | None = None

    # ---------- read ----------

    def read(
        self,
        note: str,
        *,
        offset: int = 0,
        max_length: int = 50000,
        section: str | None = None,
        include_links: bool = False,
        notes: list[str] | None = None,
        outline_only: bool = False,
        known_hash: str | None = None,
        fields: list[str] | None = None,
        verbosity: str = "compact",
    ) -> dict:
        """Read a content window (or section slice, heading outline, selected
        fields, ETag skip via ``known_hash``, or batch of additional notes)."""
        try:
            field_set: set[str] | None = None
            if fields is not None:
                unknown_fields = sorted(set(fields) - ALLOWED_READ_FIELDS)
                if unknown_fields:
                    raise InvalidArguments(
                        f"unknown read fields: {', '.join(unknown_fields)}",
                        f"allowed:{','.join(sorted(ALLOWED_READ_FIELDS))}",
                    )
                field_set = set(fields)
                if "outline" in field_set:
                    outline_only = True
                if "links" in field_set:
                    include_links = True

            path = self._existing(note)
            content = read_preserving_newlines(path.absolute)
            full_hash = self._digest(content)
            wire_hash = short_hash(full_hash)

            if known_hash and hash_matches(full_hash, known_hash) and notes is None:
                payload = NoteReadResponse(
                    note=path.rel,
                    hash=wire_hash,
                    unchanged=True,
                    trust=UNTRUSTED,
                ).model_dump(exclude_unset=True)
                self._read_outcome(
                    payload["note"], ok=True, error=None, body_failed=False, unchanged=True
                )
                return payload

            matched_section: str | None = None
            want_body = field_set is None or bool(field_set & {"content", "outline"})
            target_text = content
            if outline_only:
                if section is not None:
                    raise InvalidArguments(
                        "outline_only and section are mutually exclusive",
                        "pass_one:outline_only|section",
                    )
                target_text = extract_outline(content)
            elif section is not None:
                sliced = extract_section(content, section)
                if sliced is None:
                    raise InvalidArguments(
                        f"section {section!r} not found in note",
                        "check_heading_or_outline_only",
                    )
                matched_section, target_text = sliced
            total = len(target_text)
            start = max(0, min(int(offset), total))
            window = min(max(1, int(max_length)), 200000)
            visible = target_text[start : start + window]
            is_truncated = start + len(visible) < total
            extra_fields: dict = {}
            if want_body:
                extra_fields["content"] = visible
                if verbosity == "full" or start > 0 or is_truncated:
                    extra_fields["offset"] = start
                    extra_fields["total_length"] = total
                    extra_fields["truncated"] = is_truncated
            if outline_only:
                extra_fields["outline_only"] = True
            if matched_section is not None:
                extra_fields["section"] = matched_section
            if include_links:
                fm, tags, outlinks, backlinks = resolve_note_links_from_vault(
                    self.root, path.rel, content, rag_db=self.rag_db
                )
                extra_fields["frontmatter"] = fm
                extra_fields["tags"] = tags
                extra_fields["outlinks"] = outlinks
                extra_fields["backlinks"] = backlinks
            elif field_set is not None and "frontmatter" in field_set:
                extra_fields["frontmatter"] = parse_frontmatter(content)
            if notes is not None:
                # Never duplicate the primary note inside batch: top-level already
                # carries it (eliminates 100% duplicate body tokens in batch reads).
                additional = [n for n in notes if n != note]
                extra_fields["batch"] = self._read_batch(
                    additional,
                    offset=offset,
                    max_length=max_length,
                    section=section,
                    include_links=include_links,
                    outline_only=outline_only,
                    field_set=field_set,
                    verbosity=verbosity,
                )
            payload = NoteReadResponse(
                note=path.rel,
                hash=wire_hash,
                trust=UNTRUSTED,
                **extra_fields,
            ).model_dump(exclude_unset=True)
        except GatewayError as error:
            self._read_outcome(note, ok=False, error=error.code, body_failed=True)
            raise
        except LockConflictError:
            self._read_outcome(note, ok=False, error="LOCK_BUSY", body_failed=True)
            raise
        except Exception:
            self._read_outcome(note, ok=False, error="INTERNAL", body_failed=True)
            raise
        self._read_outcome(
            payload["note"], ok=True, error=None, body_failed=False, total_length=total
        )
        return payload

    def _read_batch(
        self,
        note_list: list[str],
        *,
        offset: int,
        max_length: int,
        section: str | None,
        include_links: bool,
        outline_only: bool = False,
        field_set: set[str] | None = None,
        verbosity: str = "compact",
    ) -> list[dict]:
        items: list[dict] = []
        want_body = field_set is None or bool(field_set & {"content", "outline"})
        for target_note in note_list:
            try:
                p = self._existing(target_note)
                raw = read_preserving_newlines(p.absolute)
                full_hash = self._digest(raw)
                sec_title: str | None = None
                text = raw
                if outline_only:
                    text = extract_outline(raw)
                elif section is not None:
                    sliced = extract_section(raw, section)
                    if sliced is None:
                        raise InvalidArguments(
                            f"section {section!r} not found in note",
                            "check_heading_or_outline_only",
                        )
                    sec_title, text = sliced
                tot = len(text)
                st = max(0, min(int(offset), tot))
                win = min(max(1, int(max_length)), 200000)
                vis = text[st : st + win]
                is_trunc = st + len(vis) < tot
                entry: dict = {
                    "note": p.rel,
                    "ok": True,
                    "hash": short_hash(full_hash),
                }
                if want_body:
                    entry["content"] = vis
                    if verbosity == "full" or st > 0 or is_trunc:
                        entry["offset"] = st
                        entry["total_length"] = tot
                        entry["truncated"] = is_trunc
                if outline_only:
                    entry["outline_only"] = True
                if sec_title is not None:
                    entry["section"] = sec_title
                if include_links:
                    fm, tags, outlinks, backlinks = resolve_note_links_from_vault(
                        self.root, p.rel, raw, rag_db=self.rag_db
                    )
                    entry["frontmatter"] = fm
                    entry["tags"] = tags
                    entry["outlinks"] = outlinks
                    entry["backlinks"] = backlinks
                elif field_set is not None and "frontmatter" in field_set:
                    entry["frontmatter"] = parse_frontmatter(raw)
                self._read_outcome(
                    p.rel, ok=True, error=None, body_failed=False, total_length=tot
                )
                items.append(entry)
            except GatewayError as err:
                self._read_outcome(
                    target_note, ok=False, error=err.code, body_failed=True
                )
                items.append(
                    {
                        "note": target_note,
                        "ok": False,
                        "error": err.code,
                        "message": err.message,
                    }
                )
        return items

    def _read_outcome(
        self, note: str, *, ok: bool, error: str | None, body_failed: bool, **extra
    ) -> None:
        details = dict(extra)
        if error:
            details["error"] = error
        try:
            # Security refusals (ok=False, e.g. PRIVATE_DENY) stay fsync-durable;
            # routine ok reads still join the hash chain without NTFS fsync stall.
            self.audit.record(
                "note_read", note, phase="outcome", ok=ok, durable=not ok, **details
            )
        except Exception:
            if not body_failed:
                raise

    def list(
        self,
        *,
        folder: str | None = None,
        pattern: str | None = None,
        limit: int = 100,
        offset: int = 0,
        tag: str | None = None,
        include_tags: bool = False,
    ) -> dict:
        base = self.root if not folder else self._parse(folder).absolute
        if not base.exists():
            raise NoteNotFound(folder or "(vault root)")
        needle = pattern.lower() if pattern else None
        req_tag = tag.lstrip("#").strip().lower() if tag and tag.strip() else None
        # Fast path: with a clean index the tags come from document_meta in one
        # SQL read instead of one disk read per listed note. The folder scope
        # pushes down into the query so a folder listing parses that subtree's
        # tags, not the whole vault's.
        cached_tags = (
            load_tags_map(self.rag_db, folder_prefix=folder)
            if (req_tag is not None or include_tags)
            else None
        )
        tag_counts: dict[str, int] = {}
        resolved_root = self.root.resolve()
        entries: list[dict] = []
        for directory, dirnames, filenames in os.walk(base):
            # ".obsidian" holds editor config; "95_private" is the policy's
            # private-zone literal (core/policy._RULES matches the name at any
            # depth), so pruning the subtree at every level is zone-correct —
            # the per-file read_allowed refusals below stay as defense in
            # depth, but the walk no longer burns a from_disk call per
            # private file.
            dirnames[:] = [
                name
                for name in dirnames
                if name.lower() not in (".obsidian", "95_private")
            ]
            for name in filenames:
                if not name.lower().endswith(MARKDOWN_SUFFIX):
                    continue
                file = Path(directory) / name
                try:
                    path = NotePath.from_disk(resolved_root, file)
                except (VaultPathError, ValueError):
                    continue
                if not read_allowed(path.key):
                    continue
                rel = path.rel
                if needle and needle not in rel.lower():
                    continue
                if req_tag is not None or include_tags:
                    note_tags = (
                        cached_tags.get(rel) if cached_tags is not None else None
                    )
                    if note_tags is None:
                        try:
                            note_tags = extract_tags(read_preserving_newlines(file))
                        except OSError:
                            note_tags = []
                    if include_tags:
                        for t in note_tags:
                            tag_counts[t] = tag_counts.get(t, 0) + 1
                    if req_tag is not None and req_tag not in note_tags:
                        continue
                stat = file.stat()
                entries.append(
                    {
                        "note": rel,
                        "updated_at": datetime.fromtimestamp(
                            stat.st_mtime, timezone.utc
                        ).isoformat(),
                        "size": stat.st_size,
                    }
                )
        entries.sort(key=lambda item: item["updated_at"], reverse=True)
        bounded = max(1, min(int(limit), 500))
        start = max(0, int(offset))
        page = entries[start : start + bounded]
        self.audit.record(
            "note_list", folder or "", phase="outcome", ok=True, durable=False, returned=len(page)
        )
        extra: dict = {}
        if include_tags:
            extra["tag_counts"] = dict(sorted(tag_counts.items()))
        return NoteListResponse(
            folder=folder or "",
            total=len(entries),
            offset=start,
            count=len(page),
            has_more=start + len(page) < len(entries),
            notes=page,
            **extra,
        ).model_dump(exclude_unset=True)

    # ---------- create ----------

    def create(
        self,
        *,
        folder: str | None = None,
        filename: str,
        content: str,
        overwrite: bool = False,
        expected_hash: str | None = None,
        target_dir: str | None = None,
        meta: dict | None = None,
        tags: list[str] | None = None,
        links: list[str] | None = None,
        supersedes: list[str] | None = None,
    ) -> dict:
        audit_target = (
            f"{target_dir.strip('/')}/{filename}"
            if target_dir
            else f"00_Inbox/{folder}/{filename}"
        )
        with audited(self.audit, "note_create", audit_target) as outcome:
            return self._create_impl(
                folder,
                filename,
                content,
                overwrite=overwrite,
                expected_hash=expected_hash,
                target_dir=target_dir,
                meta=meta,
                tags=tags,
                links=links,
                supersedes=supersedes,
                outcome=outcome,
            )

    def _create_impl(
        self,
        folder: str | None,
        filename: str,
        content: str,
        *,
        overwrite: bool,
        expected_hash: str | None,
        target_dir: str | None = None,
        meta: dict | None = None,
        tags: list[str] | None = None,
        links: list[str] | None = None,
        supersedes: list[str] | None = None,
        outcome: dict,
    ) -> dict:
        safe_name = Path(filename.replace("\\", "/")).name
        if not safe_name.lower().endswith(MARKDOWN_SUFFIX):
            raise InvalidArguments("Markdown filename required", "Pass a name ending in .md")
        if target_dir is not None and str(target_dir).strip():
            rel_dir = str(target_dir).replace("\\", "/").strip("/")
            path = self._writable(f"{rel_dir}/{safe_name}")
        else:
            if not folder or folder not in self.inbox_folders:
                raise InvalidArguments(
                    f"folder must be one of {list(self.inbox_folders)}",
                    "Use one of the configured inbox folders or pass target_dir",
                )
            # The destination is derived from the policy, not from the caller's string:
            # a traversal in `filename` cannot escape because only the basename survives.
            destination = self.root / "00_Inbox" / folder / safe_name
            path = NotePath.from_disk(self.root, destination)
            path.assert_writable()

        # Synthesize compact frontmatter when structured meta/tags/links/supersedes are passed.
        if meta or tags is not None or links is not None or supersedes is not None:
            merged: dict = {}
            if isinstance(meta, dict):
                for key, value in meta.items():
                    if key in METADATA_FIELDS:
                        merged[key] = value
            if tags is not None:
                merged["tags"] = tags
            if links is not None:
                merged["relates_to"] = links
            if supersedes is not None:
                merged["supersedes"] = supersedes
            if "updated_at" not in merged and "updated_at" not in parse_frontmatter(content):
                merged["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if merged:
                if content.startswith("---"):
                    content = apply_frontmatter(content, merged)
                else:
                    header_lines = [f"{k}: {yaml_scalar(v)}" for k, v in merged.items()]
                    header = "---\n" + "\n".join(header_lines) + "\n---\n\n"
                    content = header + content.lstrip("\n")
        # Before any filesystem work: both branches below end in raw os calls
        # whose overlong-component failure escapes dispatch unstructured.
        assert_component_lengths(path.rel)
        # An overwrite is a mutation of existing content and therefore obeys the
        # same contract as append/patch/meta/move: hash required, re-verified
        # under the lock. The production gateway accepted `overwrite: true` as a
        # way to opt out of optimistic concurrency entirely, while the tool
        # description still promised it never overwrote.
        if overwrite and expected_hash is None and path.absolute.exists():
            raise HashRequired()
        path.absolute.parent.mkdir(parents=True, exist_ok=True)
        if overwrite:
            try:
                with FileLock(
                    self.lock_dir,
                    path.absolute,
                    relative_name=path.rel,
                    stale_after_seconds=self.stale_lock_seconds,
                ):
                    if path.absolute.exists():
                        current = read_preserving_newlines(path.absolute)
                        self._assert_hash(current, expected_hash)
                    write_atomic(path.absolute, content)
            except LockConflictError as error:
                raise GatewayError(
                    "LOCK_BUSY", str(error), "Retry in a few seconds"
                ) from error
            result = "overwritten"
        else:
            try:
                handle = os.open(path.absolute, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except OSError as open_error:
                if open_error.errno != errno.EEXIST:
                    # The UTF-16 gate above is Win32's rule. A POSIX
                    # filesystem caps a component at 255 *bytes*, so a name
                    # that clears the Win32 gate can still fail here with
                    # ENAMETOOLONG — and a raw OSError escaping dispatch is
                    # the SDK's opaque "Error executing tool", the exact shape
                    # the error contract exists to prevent.
                    raise InvalidArguments(
                        f"Filename is not materializable on this filesystem"
                        f" ({open_error.strerror or open_error})",
                        "Shorten the filename (byte length counts, not just"
                        " character count)",
                    ) from open_error
                # Production hard-failed here, so a re-run could never recover.
                # The candidate carries "-{index}" on top of the caller's stem,
                # so a name that passed the gate on its own (a 252-unit stem is
                # 255 units with ".md") can overflow the component limit here,
                # and that refusal arrived as a raw OSError [Errno 22] escaping
                # dispatch. Truncate the stem per candidate so the suffix always
                # fits; stems within the reserve keep their exact "-2" name.
                suffix = path.absolute.suffix
                index = 2
                while True:
                    room = MAX_COMPONENT_UTF16_UNITS - len(suffix) - len(f"-{index}")
                    stem = utf16_truncate(path.absolute.stem, room)
                    candidate = path.absolute.with_name(f"{stem}-{index}{suffix}")
                    try:
                        handle = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    except FileExistsError:
                        index += 1
                        continue
                    path = NotePath.from_disk(self.root, candidate)
                    break
            with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            result = "created"
        outcome["result"] = result
        outcome["created"] = path.rel
        return NoteCreateResponse(
            created=path.rel, result=result, hash=short_hash(self._digest(content))
        ).model_dump(exclude_unset=True)

    # ---------- append ----------

    def append(self, note: str, content: str, *, expected_hash: str | None) -> dict:
        with audited(self.audit, "note_append", note):
            return self._append_impl(note, content, expected_hash=expected_hash)

    def _append_impl(
        self, note: str, content: str, *, expected_hash: str | None
    ) -> dict:
        path = self._existing(note)
        self._require_hash(expected_hash)
        try:
            with FileLock(
                self.lock_dir,
                path.absolute,
                relative_name=path.rel,
                stale_after_seconds=self.stale_lock_seconds,
            ):
                current = read_preserving_newlines(path.absolute)
                self._assert_hash(current, expected_hash)
                updated = f"{current}\n{content}\n"
                write_atomic(path.absolute, updated)
        except LockConflictError as error:
            raise GatewayError("LOCK_BUSY", str(error), "Retry in a few seconds") from error
        return NoteAppendResponse(
            appended=path.rel, hash=short_hash(self._digest(updated))
        ).model_dump(exclude_unset=True)

    # ---------- patch ----------

    def patch(
        self,
        note: str,
        *,
        expected_hash: str | None,
        operation: str | None = None,
        target: str | None = None,
        content: str | None = None,
        operations: list[dict] | None = None,
        preview: bool = False,
        verbosity: str = "compact",
    ) -> dict:
        """Edit a note body (single operation or atomic batch of operations).

        AI-first default: ``preview=False`` applies directly under the hash lock
        with zero diff echo in compact mode; pass ``preview=True`` for dry-run diff.
        """
        with audited(self.audit, "note_patch", note) as outcome:
            result = self._patch_impl(
                note,
                expected_hash=expected_hash,
                operation=operation,
                target=target,
                content=content,
                operations=operations,
                preview=preview,
                verbosity=verbosity,
            )
            if not result.get("preview"):
                outcome["patch_mode"] = "batch" if operations else operation
            return result

    def _patch_impl(
        self,
        note: str,
        *,
        expected_hash: str | None,
        operation: str | None,
        target: str | None,
        content: str | None,
        operations: list[dict] | None,
        preview: bool,
        verbosity: str = "compact",
    ) -> dict:
        path = self._existing(note)
        self._require_hash(expected_hash)
        if operations is not None:
            if not isinstance(operations, list) or not operations:
                raise InvalidArguments(
                    "operations must be a non-empty list",
                    "Pass at least one patch operation dict",
                )
            op_list = operations
            mode_label = "batch"
        else:
            op_list = [
                {
                    "operation": operation,
                    "target": target,
                    "content": content if content is not None else "",
                }
            ]
            mode_label = str(operation or "")

        for step in op_list:
            if not isinstance(step, dict):
                raise InvalidArguments(
                    "Each patch operation must be an object",
                    "Pass {operation, target, content}",
                )
            step_op = step.get("operation")
            step_target = step.get("target")
            step_content = step.get("content", "")
            if step_op not in ("replace", "replace_section", "insert_after_heading"):
                raise InvalidArguments(
                    f"Unknown operation: {step_op}",
                    "Use replace, replace_section, or insert_after_heading",
                )
            if not isinstance(step_target, str) or not step_target:
                raise InvalidArguments(
                    "target is required",
                    "Provide the exact text or heading to edit",
                )
            if not isinstance(step_content, str):
                raise InvalidArguments(
                    "content must be a string",
                    "Provide replacement text as a string",
                )

        original = read_preserving_newlines(path.absolute)
        self._assert_hash(original, expected_hash)
        updated = original
        for step in op_list:
            updated = self._apply_patch(
                updated,
                step["operation"],
                step["target"],
                step.get("content", ""),
            )
        if preview:
            diff = unified_diff(path.rel, original, updated)
            self.audit.record(
                "note_patch", path.rel, phase="preview", ok=True, patch_mode=mode_label
            )
            return NotePatchResponse(
                note=path.rel,
                preview=True,
                operation=mode_label,
                diff=diff,
                hash_before=short_hash(self._digest(original)),
                hash_after=short_hash(self._digest(updated)),
                requires_confirmation=True,
            ).model_dump(exclude_unset=True)
        try:
            with FileLock(
                self.lock_dir,
                path.absolute,
                relative_name=path.rel,
                stale_after_seconds=self.stale_lock_seconds,
            ):
                self._assert_hash(read_preserving_newlines(path.absolute), expected_hash)
                write_atomic(path.absolute, updated)
        except LockConflictError as error:
            raise GatewayError("LOCK_BUSY", str(error), "retry_after_delay") from error
        resp_fields: dict = {
            "note": path.rel,
            "preview": False,
            "applied": True,
            "ops": len(op_list),
            "hash": short_hash(self._digest(updated)),
        }
        if verbosity == "full":
            resp_fields["diff"] = unified_diff(path.rel, original, updated)
        return NotePatchResponse(**resp_fields).model_dump(exclude_unset=True)

    def _apply_patch(self, original: str, operation: str, target: str, content: str) -> str:
        if operation == "replace":
            occurrences = original.count(target)
            if occurrences == 0:
                raise InvalidArguments(
                    "target not found in note",
                    "Read the note and copy the exact text to replace",
                )
            if occurrences > 1:
                raise InvalidArguments(
                    f"target is ambiguous ({occurrences} occurrences)",
                    "Include more surrounding text so the anchor matches exactly once",
                )
            return original.replace(target, content, 1)
        if operation == "replace_section":
            pattern = re.compile(rf"^(#{{1,6}})\s+{re.escape(target)}\s*$", re.MULTILINE)
            matches = list(pattern.finditer(original))
            if len(matches) != 1:
                raise InvalidArguments(
                    f"heading {target!r} matched {len(matches)} times",
                    "Pass the exact heading text; it must be unique",
                )
            start = matches[0].start()
            level = len(matches[0].group(1))
            following = re.search(
                rf"^#{{1,{level}}}\s+", original[matches[0].end() :], re.MULTILINE
            )
            end = (
                matches[0].end() + following.start()
                if following
                else len(original)
            )
            body = content.rstrip("\n")
            return f"{original[:start]}{target_heading(matches[0], body)}{original[end:]}"
        # insert_after_heading
        pattern = re.compile(rf"^(#{{1,6}})\s+{re.escape(target)}\s*$", re.MULTILINE)
        matches = list(pattern.finditer(original))
        if len(matches) != 1:
            raise InvalidArguments(
                f"heading {target!r} matched {len(matches)} times",
                "Pass the exact heading text; it must be unique",
            )
        insert_at = matches[0].end()
        return f"{original[:insert_at]}\n{content.rstrip()}\n{original[insert_at:]}"

    # ---------- metadata ----------

    def metadata(self, note: str, fields: dict, *, expected_hash: str | None) -> dict:
        with audited(self.audit, "note_meta", note) as outcome:
            return self._metadata_impl(
                note, fields, expected_hash=expected_hash, outcome=outcome
            )

    def _metadata_impl(
        self, note: str, fields: dict, *, expected_hash: str | None, outcome: dict
    ) -> dict:
        path = self._existing(note)
        self._require_hash(expected_hash)
        allowed = {key: value for key, value in fields.items() if key in METADATA_FIELDS}
        dropped = sorted(set(fields) - set(allowed))
        if not allowed:
            raise InvalidArguments(
                f"No allowed fields in {sorted(fields)}",
                f"Allowed fields: {sorted(METADATA_FIELDS)}",
            )
        try:
            with FileLock(
                self.lock_dir,
                path.absolute,
                relative_name=path.rel,
                stale_after_seconds=self.stale_lock_seconds,
            ):
                content = read_preserving_newlines(path.absolute)
                self._assert_hash(content, expected_hash)
                updated = apply_frontmatter(content, allowed)
                write_atomic(path.absolute, updated)
        except LockConflictError as error:
            raise GatewayError("LOCK_BUSY", str(error), "Retry in a few seconds") from error
        outcome["keys"] = sorted(allowed)
        return NoteMetaResponse(
            updated=path.rel,
            fields=allowed,
            dropped=dropped,
            hash=short_hash(self._digest(updated)),
        ).model_dump(exclude_unset=True)

    # ---------- move ----------

    def move(self, note: str, destination: str, *, expected_hash: str | None) -> dict:
        with audited(self.audit, "note_move", note) as outcome:
            return self._move_impl(
                note, destination, expected_hash=expected_hash, outcome=outcome
            )

    def _move_impl(
        self, note: str, destination: str, *, expected_hash: str | None, outcome: dict
    ) -> dict:
        source = self._existing(note)
        self._require_hash(expected_hash)
        target = self._writable(destination)
        # The destination is refused before its lock or os.replace: a component
        # over the limit fails there with a raw OSError, not a contract error.
        assert_component_lengths(target.rel)
        # A case-only rename (GARDEN.md -> garden.md) names the source file on
        # NTFS: a legal rename, not a collision. On a case-sensitive
        # filesystem the two spellings are distinct files, but the lock layer
        # still folds them to one key (locking.py keys on lower()), so taking
        # both locks would self-deadlock there instead. Either way exactly one
        # lock may be held, so "same target" means "one lock file".
        same_file = target.absolute.exists() and _same_file(
            source.absolute, target.absolute
        )
        same_lock = _same_lock_target(source.absolute, target.absolute)
        if target.absolute.exists() and not (same_file or same_lock):
            raise InvalidArguments(
                "Destination already exists", "Choose a path that does not yet exist"
            )
        try:
            # Both endpoints are locked when they differ: the check above ran
            # outside any lock, so a concurrent writer could create the
            # destination between it and os.replace, which would silently
            # overwrite that note — an unrecoverable loss, because moves
            # leave no manifest to roll back from. Holding the target's lock
            # makes the re-check below race-free against every gateway
            # writer.
            with ExitStack() as stack:
                stack.enter_context(
                    FileLock(
                        self.lock_dir,
                        source.absolute,
                        relative_name=source.rel,
                        stale_after_seconds=self.stale_lock_seconds,
                    )
                )
                if not same_lock:
                    stack.enter_context(
                        FileLock(
                            self.lock_dir,
                            target.absolute,
                            relative_name=target.rel,
                            stale_after_seconds=self.stale_lock_seconds,
                        )
                    )
                if target.absolute.exists() and not _same_file(
                    source.absolute, target.absolute
                ):
                    raise InvalidArguments(
                        "Destination already exists",
                        "Choose a path that does not yet exist",
                    )
                self._assert_hash(
                    read_preserving_newlines(source.absolute), expected_hash
                )
                replace_target = target.absolute
                if same_lock:
                    # The parse resolved the destination onto the existing
                    # file's on-disk casing, erasing the caller's intended
                    # spelling (GARDEN.md -> garden.md became GARDEN.md ->
                    # GARDEN.md). A case-only rename must hand Windows the
                    # caller's name spelling, or os.replace would replace the
                    # file with itself and change nothing. A same-file
                    # spelling that is NOT a pure case difference (8.3 short
                    # names, trailing-dot forms) is refused: reporting success
                    # while changing nothing would be a false ok, and
                    # literally renaming onto it is worse.
                    caller_name = Path(destination.replace("\\", "/")).name
                    if NotePath.fold(caller_name) == NotePath.fold(
                        source.absolute.name
                    ):
                        replace_target = target.absolute.with_name(caller_name)
                    else:
                        raise InvalidArguments(
                            "Destination names the same file under a spelling"
                            " that is not a case-only rename",
                            "Use the exact current spelling with different"
                            " casing, or choose a new name",
                        )
                target.absolute.parent.mkdir(parents=True, exist_ok=True)
                os.replace(source.absolute, replace_target)
        except LockConflictError as error:
            raise GatewayError("LOCK_BUSY", str(error), "Retry in a few seconds") from error
        # Post-rename derivation: for the case-only rename the disk now holds
        # the caller's spelling, so from_disk reports the spelling the move
        # actually produced rather than the pre-resolved one.
        renamed = NotePath.from_disk(self.root, replace_target)
        outcome["destination"] = renamed.rel
        return NoteMoveResponse(moved=source.rel, destination=renamed.rel).model_dump(
            exclude_unset=True
        )

    # ---------- helpers ----------

    def _parse(self, note: str) -> NotePath:
        try:
            return NotePath.parse(self.root, note)
        except VaultPathError as error:
            raise PathDenied(str(error)) from error

    def _writable(self, note: str) -> NotePath:
        """Parse and prove the destination is writable. Parking a note inside
        the private zone is the relocation half of the same boundary as reading
        it: the refusal must carry the PRIVATE_DENY contract (and reach the
        caller with a recovery), not escape as a raw PermissionError the SDK
        flattens to 'Error executing tool'. The Node health check asserted this
        (moveIntoPrivateDenied) against the gateway it retired."""
        path = self._parse(note)
        try:
            path.assert_writable()
        except PrivateNoteError as error:
            raise PrivateDenied() from error
        return path

    def _existing(self, note: str) -> NotePath:
        path = self._parse(note)
        # Zone before existence: a private path must be refused as private, never
        # reported as missing (which would confirm whether a file exists).
        try:
            path.assert_readable()
        except PrivateNoteError as error:
            raise PrivateDenied() from error
        if not path.absolute.exists():
            raise NoteNotFound(note)
        return path

    def _require_hash(self, expected_hash: str | None) -> None:
        # No manual audit line here: the mutation runs inside `audited`, which
        # records the HASH_REQUIRED outcome for every rejection path uniformly.
        if not expected_hash:
            raise HashRequired()

    def _assert_hash(self, content: str, expected_hash: str | None) -> None:
        actual = self._digest(content)
        if not hash_matches(actual, expected_hash):
            raise HashConflict(actual_hash=short_hash(actual), total_length=len(content))

    @staticmethod
    def _digest(content: str) -> str:
        return sha256_text(content)

    @staticmethod
    def digest_file(path: Path) -> str:
        """Hash over raw bytes."""
        return sha256_bytes(path.read_bytes())


def _same_file(source: Path, target: Path) -> bool:
    """Whether both spellings name one file — the NTFS case-only rename
    (``GARDEN.md`` answers to ``garden.md``), which a plain ``exists()``
    cannot distinguish from a real collision."""
    try:
        return os.path.samefile(source, target)
    except OSError:
        return False


def _same_lock_target(source: Path, target: Path) -> bool:
    """Whether both paths hash to one lock file.

    FileLock keys on ``str(target).lower()`` so Windows cannot take two locks
    for one file. On a case-sensitive filesystem that folding still merges
    ``GARDEN.md`` and ``garden.md`` into a single key — two *distinct* files
    that would then self-deadlock if both were locked. Anything the lock layer
    treats as one target must be treated as one target here too.
    """
    return str(source).lower() == str(target).lower()


def target_heading(match: re.Match, body: str) -> str:
    return f"{match.group(0)}\n\n{body}\n"


_NEEDS_QUOTE = re.compile(r"""[:#\[\]{}&*!|>'"%@`\n]|^\s|\s$|^(true|false|null|~|-?\d+(\.\d+)?)$""", re.IGNORECASE)


def yaml_scalar(value: object) -> str:
    """Render a scalar the way a human would write it.

    Production emitted ``json.dumps(value)`` unconditionally, so every string
    became ``status: "inbox"`` — valid, but non-idiomatic YAML that a person
    editing the note by hand would never write.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (list, tuple)):
        return json.dumps(list(value), ensure_ascii=False)
    text = str(value)
    return json.dumps(text, ensure_ascii=False) if _NEEDS_QUOTE.search(text) else text


def apply_frontmatter(content: str, fields: dict) -> str:
    if not content.startswith("---"):
        raise InvalidArguments(
            "Note has no frontmatter", "Add a frontmatter block or use append instead"
        )
    end = content.find("\n---", 3)
    if end < 0:
        raise InvalidArguments(
            "Unterminated frontmatter", "Close the frontmatter block with ---"
        )
    front = content[:end]
    for key, value in fields.items():
        line = f"{key}: {yaml_scalar(value)}"
        # Strip any indented YAML block-sequence items (`  - item`) under the
        # replaced key so updating a block list never leaves orphaned list lines.
        pattern = re.compile(
            rf"^{re.escape(key)}:[^\n]*(?:\n[ \t]+-[^\n]*)*",
            re.MULTILINE,
        )
        # Function-form replacement: the value is caller-controlled text, and a
        # string replacement template would interpret backslashes in it
        # (`research\crypto` crashed with re.error; `a\1` wrote control
        # characters). The lambda makes every value literal.
        front = (
            pattern.sub(lambda _match, line=line: line, front)
            if pattern.search(front)
            else f"{front}\n{line}"
        )
    return f"{front}{content[end:]}"


def unified_diff(note: str, before: str, after: str) -> str:
    import difflib

    diff = difflib.unified_diff(
        before.splitlines(keepends=True),
        after.splitlines(keepends=True),
        fromfile=f"a/{note}",
        tofile=f"b/{note}",
        n=3,
    )
    return "".join(diff)
