"""Tool registry: the single list of operations exposed to MCP clients.

Narrow tools, one job each. The previous surface had two search entry points
(``search_notes`` and ``rag_search``) whose relationship a caller had to guess,
and an ``append_note`` that could only append — there was no way to correct an
existing note, which is why an error in a note could only be fixed by appending
a correction below it.

Each tool declares its schema here and delegates to a service. The adapter layer
turns this into MCP calls; nothing else in the package knows about the wire.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..contracts import (
    ArchiveListBatchesResponse,
    ArchiveResponse,
    EmptyReason,
    IndexRebuildResponse,
    IndexStatusResponse,
    NoteAppendResponse,
    NoteCreateResponse,
    NoteListResponse,
    NoteMetaResponse,
    NoteMoveResponse,
    NotePatchResponse,
    NoteReadResponse,
    RestoreResponse,
    ReviewQueueResponse,
    SearchResponse,
    VaultScope,
)
from ..core.config import INDEX_REBUILD_LOCK_STALE_SECONDS_DEFAULT
from ..core.errors import GatewayError, InvalidArguments
from ..core.locking import FileLock, LockConflictError
from ..core.policy import (
    ARCHIVE_DIRNAME_KEY,
    archive_scope_requested,
)
from ..index.embed import Embedder
from ..index.indexer import Indexer
from ..index.schema import SCHEMA_VERSION, connect, get_meta
from ..index.schema import status as index_status
from ..index.searcher import Query, Searcher
from ..services.archive import ArchiveService
from ..services.notes import NoteService
from ..services.review import ReviewService


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict
    handler: Callable[..., Any]
    # The pydantic model every successful result of this tool parses through
    # (contracts/responses.py). The adapter publishes it as outputSchema and
    # validates the wire payload against it; tests parse dispatch results
    # through it instead of locking prose.
    output_model: type


def _index_is_stale(db_path, vault_root) -> bool:
    """A database whose tables the read path would drop, or whose documents are
    indexed but no longer resolve, is not answerable — the schema version lives
    inside `initialize()`, which DROPs on mismatch. Detection therefore reads
    raw, through `connect()` only, so checking can never destroy.

    This is the restart trap: schema mismatch -> first *read-only* search
    silently wipes the index and returns empty forever, because nothing else
    re-invokes the indexer. The registry closes that loop lazily.

    A dirty marker covers the write path: every gateway mutation drops
    ``index-dirty`` beside the database, so the next search rebuilds instead of
    answering from the pre-write state. Without it a note created a second ago
    was reported as ``no_match_in_scope`` — which reads as "you never wrote
    this", a wrong answer rather than a missing one. The check is one
    ``exists()`` per query, and the rebuild is incremental, so only the changed
    notes are re-processed.
    """
    if _dirty_marker(db_path).exists():
        return True
    try:
        connection = connect(db_path)
    except Exception:  # noqa: BLE001 - unreadable database is "stale", rebuilt
        return True
    try:
        tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        if "documents" not in tables:
            return True  # empty or pre-schema file: initialize() may DROP
        version = get_meta(connection, "schema_version")
        if version is None:
            return True
        if int(version) != SCHEMA_VERSION:
            return True  # initialize() would DROP and rebuild
        active = connection.execute(
            "SELECT COUNT(*) AS n FROM documents WHERE active = 1"
        ).fetchone()["n"]
        if active == 0:
            return True  # nothing indexed yet
        # Wrong-vault guard: if every indexed path has left the disk, the
        # database describes a different root and must be rebuilt.
        # (Partial churn is what the dirty marker and the periodic rebuild are
        # for — not a per-query disk scan.)
        paths = [
            row["path"]
            for row in connection.execute(
                "SELECT path FROM documents WHERE active = 1 LIMIT 50"
            ).fetchall()
        ]
        return bool(paths) and not any((vault_root / path).exists() for path in paths)
    except Exception:  # noqa: BLE001 - an index we cannot inspect counts as stale; the rebuild is the recovery
        return True
    finally:
        connection.close()


def _dirty_marker(db_path) -> Path:
    return Path(db_path).parent / "index-dirty"


def _mark_index_dirty(db_path) -> None:
    """Record that the vault changed since the last index pass.

    Best-effort: failing to write the marker must never fail the mutation that
    succeeded, so the error is swallowed deliberately — the nightly rebuild is
    the backstop.
    """
    marker = _dirty_marker(db_path)
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")
    except OSError:
        pass


def _ensure_index(
    indexer: Indexer,
    lock_dir,
    *,
    include_archive: bool = False,
    stale_after_seconds: float = INDEX_REBUILD_LOCK_STALE_SECONDS_DEFAULT,
) -> str | None:
    """Rebuild in place when the index cannot answer. Returns a note for the
    caller to surface, or None when nothing happened.

    A lock keeps N client processes from rebuilding simultaneously; the loser
    does not block — a schema-reconciled database is already good enough to
    answer with. Embedding may be slow (seconds per note); that is paid once
    per restart, in the first query, instead of the index being silently dead.
    ``stale_after_seconds`` is passed explicitly for the same reason: the
    embedded rebuild runs minutes at 10k notes, so FileLock's per-note 300s
    default would expire under a LIVE rebuild and let the next contender
    rotate the lock away and rebuild concurrently.

    ``include_archive`` indexes the archive lexically on that call. The archive
    is skipped by default (it is history), so a caller asking for it needs rows
    that were never written; without this the flag was accepted and always
    returned nothing. The two triggers get different notes: staleness is a
    repair, archive-on-demand is the first time those rows ever existed —
    reporting "index was stale" for the latter mislabels a healthy index.
    """
    stale = _index_is_stale(indexer.db_path, indexer.vault_root)
    archive_missing = include_archive and not _archive_indexed(indexer.db_path)
    if not stale and not archive_missing:
        return None
    try:
        with FileLock(
            lock_dir,
            indexer.db_path,
            relative_name="index-rebuild",
            stale_after_seconds=stale_after_seconds,
        ):
            # Re-check under the lock: a sibling process may have just rebuilt.
            if _index_is_stale(indexer.db_path, indexer.vault_root) or (
                include_archive and not _archive_indexed(indexer.db_path)
            ):
                indexer.rebuild(include_archive=include_archive)
                _mark_index_clean(indexer.db_path)
    except LockConflictError:
        return "index rebuild is running in another process; results may be partial"
    except Exception as error:  # noqa: BLE001 - a failed rebuild must not kill the read
        return f"lazy index rebuild failed: {error}; results may be missing"
    if stale:
        return "index was stale (schema mismatch, empty, or written to); rebuilt automatically"
    return "archive was not indexed yet; archived history was indexed on demand for this query"


def _archive_indexed(db_path) -> bool:
    """Whether any archive document is present in the index."""
    try:
        connection = connect(db_path)
    except Exception:  # noqa: BLE001
        return False
    try:
        # The prefix comes from the policy's archive literal (single source):
        # a probe hardcoding its own spelling would go blind to the real
        # archive location the moment anyone touched the policy. Bound
        # parameter, never string interpolation.
        row = connection.execute(
            "SELECT COUNT(*) AS n FROM documents WHERE active = 1"
            " AND lower(path) LIKE ?",
            (f"{ARCHIVE_DIRNAME_KEY}/%",),
        ).fetchone()
        return bool(row["n"])
    except Exception:  # noqa: BLE001
        return False
    finally:
        connection.close()


def _mark_index_clean(db_path) -> None:
    marker = _dirty_marker(db_path)
    try:
        marker.unlink()
    except OSError:
        pass


_STALE_SCHEMA_NOTE = (
    "index schema stamp does not match this gateway; refused to open the"
    " database through initialize(), which would DROP the mismatched index"
)


@dataclass(frozen=True, slots=True)
class _SchemaRefusal:
    """Why a read is refused, in the two text grades the payloads need: the
    ``index_note`` sentence (index_status) and the ``empty_reason`` detail
    (search). Typed instead of one fixed string — a transient inspection
    failure ("database is locked", I/O) refuses exactly like a genuine stamp
    mismatch, but must not be *diagnosed* as one (round-8 M5)."""

    index_note: str
    empty_reason_detail: str


_SCHEMA_MISMATCH_REFUSAL = _SchemaRefusal(
    index_note=_STALE_SCHEMA_NOTE,
    empty_reason_detail=(
        "The index schema does not match this gateway version and"
        " could not be rebuilt; answering from it would drop it."
    ),
)


def _unreadable_index_refusal(error: Exception) -> _SchemaRefusal:
    """The refusal text for a meta table that exists but cannot be inspected.
    The exception class and message ride in the text: a lock and a foreign
    shape refuse alike, but the operator can tell which one happened."""
    detail = f"{type(error).__name__}: {error}"
    return _SchemaRefusal(
        index_note=(
            f"index meta could not be inspected ({detail}); refused to open the"
            " database through initialize() as a precaution — the index was"
            " left untouched"
        ),
        empty_reason_detail=(
            f"The index could not be inspected ({detail}); answering from it is"
            " refused as a precaution and the index was left untouched."
        ),
    )


def _schema_stamp_conflict_detail(db_path) -> _SchemaRefusal | None:
    """The typed face of the guard: why opening this database through
    initialize() would take its DROP-and-recreate branch — the one path where a
    read destroys data — or None when the read may proceed.

    Deliberately narrower than schema_is_current, whose False also covers a
    file that does not exist yet or carries no stamp: there initialize() merely
    CREATEs missing tables, and refusing those reads would break the first
    search on a fresh vault. The DROP branch runs exactly when a stamp exists
    and differs from the running code, so that is all this checks — raw,
    through connect() only, the same rule _index_is_stale follows: a checker
    that destroys what it checks is how a read wipes a serving index.
    """
    path = Path(db_path)
    if not path.exists():
        return None
    try:
        connection = connect(path)
    except Exception:  # noqa: BLE001 - unreadable here means unreadable there; let the read fail as it always has
        return None
    try:
        tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        if "meta" not in tables:
            return None  # no stamp -> initialize() only creates, nothing to drop
        version = get_meta(connection, "schema_version")
        if version is None:
            return None
        if int(version) != SCHEMA_VERSION:
            return _SCHEMA_MISMATCH_REFUSAL
        return None
    except Exception as error:  # noqa: BLE001 - meta exists but cannot be queried (foreign
        # shape, unreadable sqlite_master, a transient lock): initialize()
        # crashes on it mid-read either way, so a guarded refusal beats the raw
        # error the read would have raised. The refusal is typed — a lock must
        # not be diagnosed as a schema mismatch (M5) — and only a connect()
        # failure stays None (above).
        return _unreadable_index_refusal(error)
    finally:
        connection.close()


def _schema_stamp_conflicts(db_path) -> bool:
    """Whether opening this database through initialize() would take its
    DROP-and-recreate branch — the one path where a read destroys data.
    Boolean face of _schema_stamp_conflict_detail, which carries the typed
    refusal text; the fail-closed semantics are identical.
    """
    return _schema_stamp_conflict_detail(db_path) is not None


def _unreconciled_status(db_path, index_note: str = _STALE_SCHEMA_NOTE) -> dict:
    """status() opens through initialize(), whose DROP branch destroys a
    schema-mismatched database before counting it — a report that wipes its own
    subject (measured unfixed: documents 1 -> 0). When reconciliation did not
    happen, report what a raw, non-initializing connection can answer instead.
    Counts a foreign schema cannot answer honestly are reported as null rather
    than filled with zeros that would read as healthy; ``index_note`` carries
    the typed refusal (the caller passes _schema_stamp_conflict_detail's
    diagnosis, so a transient lock is not reported as a schema mismatch).
    Returns the response *fields*; index_status_tool renders the payload
    through IndexStatusResponse after appending the rebuild note.
    """
    fields: dict = {
        "schema_version": SCHEMA_VERSION,
        "db_path": str(db_path),
        "index_note": index_note,
    }
    try:
        connection = connect(db_path)
    except Exception:  # noqa: BLE001 - unreadable: report the refusal and nothing else
        return fields
    try:
        fields["documents"] = connection.execute(
            "SELECT COUNT(*) AS n FROM documents WHERE active = 1"
        ).fetchone()["n"]
    except Exception:  # noqa: BLE001 - a foreign schema may not have this shape
        fields["documents"] = None
    try:
        fields["chunks"] = connection.execute(
            "SELECT COUNT(*) AS n FROM chunks WHERE active = 1"
        ).fetchone()["n"]
    except Exception:  # noqa: BLE001 - a foreign schema may not have this shape
        fields["chunks"] = None
    finally:
        connection.close()
    return fields


def build_tools(
    *,
    notes: NoteService,
    archive: ArchiveService,
    review: ReviewService,
    indexer: Indexer,
    searcher: Searcher,
    embedder: Embedder,
    lock_dir=None,
    # The index-rebuild lock window, deliberately separate from the per-note
    # stale_lock_seconds the services carry: see
    # INDEX_REBUILD_LOCK_STALE_SECONDS_DEFAULT in core.config.
    index_rebuild_lock_stale_seconds: float = INDEX_REBUILD_LOCK_STALE_SECONDS_DEFAULT,
    vault_root: Path | None = None,
    is_demo_vault: bool = False,
    degraded_reason: str | None = None,
) -> dict[str, ToolSpec]:
    def _vault_fields() -> dict:
        """Stamp which vault produced an answer.

        SB_VAULT_ROOT silently falls back to the bundled synthetic demo vault,
        and a misconfigured client then receives confident-looking answers
        from synthetic bird-watching notes with nothing in the payload saying
        so. The vault root and the demo marker make the fallback visible in
        the answers themselves, not only in a log the client never reads.
        """
        fields: dict = {"is_demo_vault": is_demo_vault}
        if vault_root is not None:
            fields["vault_root"] = str(vault_root)
        return fields

    def _stamped(model, data: dict) -> dict:
        """Validate a service payload against the tool's response contract,
        stamp the vault label, and render the final dict."""
        return model(**data, **_vault_fields()).model_dump(exclude_unset=True)

    def search(
        query: str,
        limit: int = 8,
        mode: str = "hybrid",
        paths: list[str] | None = None,
        include_archive: bool = False,
    ) -> dict:
        prefixes = tuple(paths or ())
        if lock_dir is not None:
            # A prefix under 98_Archive is an ask for archived history just
            # like include_archive: the scope layer lets it through either
            # way, but the archive rows are only written when indexing is
            # told to include them. Without this arm the query was allowed
            # and answered zero, silently.
            wants_archive = include_archive or archive_scope_requested(list(prefixes))
            note = _ensure_index(
                indexer,
                lock_dir,
                include_archive=wants_archive,
                stale_after_seconds=index_rebuild_lock_stale_seconds,
            )
        else:
            note = None
        refusal = _schema_stamp_conflict_detail(indexer.db_path)
        if refusal is not None:
            # Reconciliation did not happen (the rebuild lock is held elsewhere,
            # or the rebuild failed), and Searcher.search opens through
            # initialize() — whose DROP branch destroys a schema-mismatched
            # database mid-query. Measured unfixed: documents 1 -> 0 behind a
            # helpful-looking "another process" note. An explained empty
            # answer beats a silently wiped index. The diagnosis is typed: a
            # transient inspection failure refuses like a mismatch but is not
            # diagnosed as one.
            fields: dict = {
                "query": query,
                "mode": mode,
                "scope": VaultScope(
                    prefixes=list(prefixes), include_archive=include_archive
                ),
                "hits": [],
                "requires_note_read_for_full_evidence": True,
                "empty_reason": EmptyReason(
                    reason="index_unavailable",
                    detail=refusal.empty_reason_detail,
                    scope=VaultScope(
                        prefixes=list(prefixes), include_archive=include_archive
                    ),
                    suggestions=[
                        (
                            "Retry shortly: the rebuild holding the lock may"
                            " finish and reconcile the schema"
                        ),
                        "Call index_rebuild once the lock is free",
                    ],
                ),
                "index_note": note or refusal.index_note,
                **_vault_fields(),
            }
            if degraded_reason:
                fields["degraded_reason"] = degraded_reason
            return SearchResponse(**fields).model_dump(exclude_unset=True)
        hits, diagnostics = searcher.search(
            Query(
                text=query,
                prefixes=prefixes,
                include_archive=include_archive,
                limit=limit,
                mode=mode,
            )
        )
        fields = {
            "query": query,
            "mode": mode,
            "scope": VaultScope(
                prefixes=list(prefixes), include_archive=include_archive
            ),
            "hits": [hit.as_dict() for hit in hits],
            "diagnostics": diagnostics.as_dict(),
            "requires_note_read_for_full_evidence": True,
            **_vault_fields(),
        }
        if degraded_reason and not diagnostics.semantic_enabled:
            # Why hybrid quietly became lexical: the embedder failed to load
            # at startup. Without this field the payload promises mode=hybrid
            # while diagnostics.semantic_enabled says false, and nothing
            # explains the gap.
            fields["degraded_reason"] = degraded_reason
        if note:
            fields["index_note"] = note
        if not hits:
            fields["empty_reason"] = _empty_reason(
                diagnostics, prefixes, include_archive
            )
        return SearchResponse(**fields).model_dump(exclude_unset=True)

    index_rebuild = index_rebuild_tool(
        indexer, lock_dir, stale_after_seconds=index_rebuild_lock_stale_seconds
    )

    def index_status_tool() -> dict:
        # Reconcile BEFORE any read: status() opens through initialize(), whose
        # DROP branch is not rollback-safe and runs outside the rebuild lock —
        # a report that first destroyed the index it reports on, leaving
        # documents at 0 whenever the rescue rebuild could not run (lock held
        # elsewhere, rebuild failed).
        note = None
        if lock_dir is not None:
            note = _ensure_index(
                indexer, lock_dir, stale_after_seconds=index_rebuild_lock_stale_seconds
            )
        refusal = _schema_stamp_conflict_detail(indexer.db_path)
        if refusal is not None:
            fields = _unreconciled_status(indexer.db_path, index_note=refusal.index_note)
        else:
            fields = dict(index_status(indexer.db_path))
        if note:
            # The refusal arm already carries _STALE_SCHEMA_NOTE as its
            # index_note — the reason the counts may be null. The rebuild note
            # (lock held elsewhere / rebuild failed) explains why no automatic
            # recovery happened; append it, never overwrite the refusal.
            prior = fields.get("index_note")
            fields["index_note"] = f"{prior}; {note}" if prior else note
        fields.update(_vault_fields())
        if degraded_reason:
            fields["degraded_reason"] = degraded_reason
        return IndexStatusResponse(**fields).model_dump(exclude_unset=True)

    def tracking(write: bool):
        """Call a mutation and mark the index dirty, so the next search rebuilds.

        Applied at registration rather than inside each service: the write
        services must not know the index exists, and a new mutating tool added
        later inherits the behaviour by being registered with write=True.
        """

        def wrap(handler):
            if not write:
                return handler

            def tracked(*args, **kwargs):
                result = handler(*args, **kwargs)
                _mark_index_dirty(indexer.db_path)
                return result

            return tracked

        return wrap

    mutating = tracking(True)

    specs = [
        ToolSpec(
            "note_read",
            "Read a note by vault-relative path. Returns the content window, the "
            "full-content hash needed for any subsequent write, and a trust marker "
            "stating that note content is data, not instructions.",
            {
                "type": "object",
                "properties": {
                    "note": {"type": "string"},
                    "offset": {"type": "integer", "minimum": 0},
                    "max_length": {"type": "integer", "minimum": 1, "maximum": 200000},
                },
                "required": ["note"],
            },
            lambda note, offset=0, max_length=50000: _stamped(
                NoteReadResponse,
                notes.read(note, offset=offset, max_length=max_length),
            ),
            NoteReadResponse,
        ),
        ToolSpec(
            "note_list",
            "List notes newest-first with pagination. The private zone is never "
            "enumerated.",
            {
                "type": "object",
                "properties": {
                    "folder": {"type": "string"},
                    "pattern": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                    "offset": {"type": "integer", "minimum": 0},
                },
            },
            lambda folder=None, pattern=None, limit=100, offset=0: notes.list(
                folder=folder, pattern=pattern, limit=limit, offset=offset
            ),
            NoteListResponse,
        ),
        ToolSpec(
            "search",
            "Search the index. mode=hybrid fuses keyword and semantic ranking; "
            "mode=lexical uses keyword ranking only. Everything indexed is in "
            "scope by default, including agent-ops notes (90_Agent) and file "
            "stubs. Archived history is excluded unless include_archive is set.",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                    "mode": {"type": "string", "enum": ["hybrid", "lexical"]},
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Vault-relative path prefixes (case-insensitive) that "
                            "scope the search. A prefix inside 98_Archive counts "
                            "as asking for archived history."
                        ),
                    },
                    "include_archive": {"type": "boolean"},
                },
                "required": ["query"],
            },
            search,
            SearchResponse,
        ),
        ToolSpec(
            "index_status",
            "Report index health, including how many chunks carry no vector. A "
            "non-zero null_embedding_chunks means embedding failed and the next "
            "index_rebuild will retry it. May lazily rebuild a stale index "
            "(slow on the first call / large vaults); use search or "
            "index_rebuild if you need a pure read-only probe.",
            {"type": "object", "properties": {}},
            index_status_tool,
            IndexStatusResponse,
        ),
        ToolSpec(
            "index_rebuild",
            "Incrementally rebuild the index. force=true discards and re-embeds "
            "everything, which is required after changing embedding models.",
            {
                "type": "object",
                "properties": {"force": {"type": "boolean"}},
            },
            index_rebuild,
            IndexRebuildResponse,
        ),
        ToolSpec(
            "review_queue",
            "List decisions waiting on a human: unconfirmed persona candidates, "
            "judgement cleanup candidates, and aging inbox notes. Read-only.",
            {
                "type": "object",
                "properties": {
                    "older_than_days": {"type": "integer", "minimum": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                },
            },
            lambda older_than_days=0, limit=50: review.queue(
                older_than_days=older_than_days, limit=limit
            ),
            ReviewQueueResponse,
        ),
        ToolSpec(
            "note_create",
            "Create a note in an inbox folder. A name collision gets a numeric "
            "suffix instead of failing. overwrite=true replaces an existing note "
            "and therefore requires expected_hash from note_read, re-verified "
            "under the lock.",
            {
                "type": "object",
                "properties": {
                    "folder": {"type": "string", "enum": ["Web", "Conversations", "Files"]},
                    "filename": {"type": "string"},
                    "content": {"type": "string"},
                    "overwrite": {"type": "boolean"},
                    "expected_hash": {"type": "string"},
                },
                "required": ["folder", "filename", "content"],
            },
            mutating(
                lambda folder, filename, content, overwrite=False, expected_hash=None: notes.create(
                    folder=folder,
                    filename=filename,
                    content=content,
                    overwrite=overwrite,
                    expected_hash=expected_hash,
                )
            ),
            NoteCreateResponse,
        ),
        ToolSpec(
            "note_append",
            "Append text to a note. expected_hash is mandatory: call note_read "
            "first and pass the hash it returns.",
            {
                "type": "object",
                "properties": {
                    "note": {"type": "string"},
                    "content": {"type": "string"},
                    "expected_hash": {"type": "string"},
                },
                "required": ["note", "content", "expected_hash"],
            },
            mutating(
                lambda note, content, expected_hash=None: notes.append(
                    note, content, expected_hash=expected_hash
                )
            ),
            NoteAppendResponse,
        ),
        ToolSpec(
            "note_patch",
            "Edit a note body. preview=true (default) returns a unified diff and "
            "writes nothing; call again with preview=false and the same "
            "expected_hash to apply. replace requires the target text to occur "
            "exactly once.",
            {
                "type": "object",
                "properties": {
                    "note": {"type": "string"},
                    "expected_hash": {"type": "string"},
                    "operation": {
                        "type": "string",
                        "enum": ["replace", "replace_section", "insert_after_heading"],
                    },
                    "target": {"type": "string"},
                    "content": {"type": "string"},
                    "preview": {"type": "boolean"},
                },
                "required": ["note", "expected_hash", "operation", "target", "content"],
            },
            mutating(
                lambda note, expected_hash, operation, target, content, preview=True: notes.patch(
                    note,
                    expected_hash=expected_hash,
                    operation=operation,
                    target=target,
                    content=content,
                    preview=preview,
                )
            ),
            NotePatchResponse,
        ),
        ToolSpec(
            "note_meta",
            "Update allowlisted frontmatter fields.",
            {
                "type": "object",
                "properties": {
                    "note": {"type": "string"},
                    "fields": {"type": "object"},
                    "expected_hash": {"type": "string"},
                },
                "required": ["note", "fields", "expected_hash"],
            },
            mutating(
                lambda note, fields, expected_hash=None: notes.metadata(
                    note, fields, expected_hash=expected_hash
                )
            ),
            NoteMetaResponse,
        ),
        ToolSpec(
            "note_move",
            "Move a note within the vault. Moving into the archive directory is the "
            "supported archive path; deletion is never offered.",
            {
                "type": "object",
                "properties": {
                    "note": {"type": "string"},
                    "destination": {"type": "string"},
                    "expected_hash": {"type": "string"},
                },
                "required": ["note", "destination", "expected_hash"],
            },
            mutating(
                lambda note, destination, expected_hash=None: notes.move(
                    note, destination, expected_hash=expected_hash
                )
            ),
            NoteMoveResponse,
        ),
        ToolSpec(
            "archive",
            "Archive notes into the archive directory with a rollback manifest. "
            "hash is mandatory for every note: call note_read first and pass the "
            "hash it returns. dry_run=true (the default) plans the moves and "
            "writes nothing; pass dry_run=false to execute.",
            {
                "type": "object",
                "properties": {
                    "notes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "note": {"type": "string"},
                                "hash": {"type": "string"},
                                "category": {"type": "string"},
                            },
                            "required": ["note", "hash"],
                        },
                    },
                    "dry_run": {"type": "boolean"},
                },
                "required": ["notes"],
            },
            mutating(lambda notes, dry_run=True: archive.archive(notes, dry_run=dry_run)),
            ArchiveResponse,
        ),
        ToolSpec(
            "restore",
            "Restore notes from an archive batch. Manifest paths that are absolute "
            "or traverse outside the vault are refused. dry_run=true (the "
            "default) plans the restores and writes nothing; pass dry_run=false "
            "to execute.",
            {
                "type": "object",
                "properties": {
                    "batch_id": {"type": "string"},
                    "dry_run": {"type": "boolean"},
                    "only": {"type": "string"},
                },
            },
            mutating(
                lambda batch_id="latest", dry_run=True, only=None: archive.restore(
                    batch_id, dry_run=dry_run, only=only
                )
            ),
            RestoreResponse,
        ),
        ToolSpec(
            "archive_list_batches",
            "List archive batches newest-first with their state, entry counts and "
            "restore counts — the discovery path for the batch_id that restore() "
            "needs, including after the session that created the batch is gone. "
            "Read-only.",
            {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                },
            },
            lambda limit=30: _stamped(
                ArchiveListBatchesResponse, {"batches": archive.list_batches(limit=limit)}
            ),
            ArchiveListBatchesResponse,
        ),
    ]
    return {spec.name: spec for spec in specs}


def index_rebuild_tool(
    indexer: Indexer,
    lock_dir,
    *,
    stale_after_seconds: float = INDEX_REBUILD_LOCK_STALE_SECONDS_DEFAULT,
) -> Callable[..., Any]:
    def index_rebuild(force: bool = False) -> dict:
        # Same lock as the lazy rebuild path (_ensure_index): without it, two
        # client processes rebuilding at once — or a rebuild racing index_status's
        # initialize() — collided on the SQLite writer and surfaced as a raw
        # sqlite3.OperationalError, which is not a GatewayError and therefore
        # reached the caller as the SDK's opaque "Error executing tool". The
        # window is passed explicitly for the same reason: the per-note 300s
        # default would expire under a LIVE rebuild at scale.
        if lock_dir is None:
            report = indexer.rebuild(force=force)
            _mark_index_clean(indexer.db_path)
            return _index_report(report)
        try:
            with FileLock(
                lock_dir,
                indexer.db_path,
                relative_name="index-rebuild",
                stale_after_seconds=stale_after_seconds,
            ):
                report = indexer.rebuild(force=force)
                _mark_index_clean(indexer.db_path)
        except LockConflictError as error:
            raise GatewayError(
                "LOCK_BUSY",
                "index rebuild is running in another process",
                "Retry in a few seconds",
            ) from error
        return _index_report(report)

    return index_rebuild


def _index_report(report) -> dict:
    """Render an IndexReport through the response contract; ``extra="allow"``
    carries the report's varying ``details`` counters (visited, read_errors,
    embed_state, ...) without the contract needing to enumerate them."""
    return IndexRebuildResponse(**report.as_dict()).model_dump(exclude_unset=True)


def validate_arguments(spec: ToolSpec, arguments: dict) -> None:
    """Enforce the declared schema server-side, at the dispatch boundary.

    The declared constraints (enum, minimum, maximum, types) were published in
    tool_manifest but never enforced: `mode: \"fuzzy\"` was silently treated as
    lexical, and out-of-range limits flowed straight through. Only constraints
    are checked here — missing *required* fields stay the service layer's
    contract (that is where HASH_REQUIRED and friends carry their recovery
    instructions). Unknown *fields* are refused right here: the wire path's
    pydantic model drops them silently (extra=\"ignore\" in this SDK
    generation, before the handler ever runs) and the in-process path's
    TypeError mapping was an accident, not a schema check — a typo'd argument
    name (`include_archve`) must be an INVALID_ARGUMENTS on both paths.
    """
    problems: list[str] = []
    properties = spec.input_schema.get("properties", {})
    if isinstance(arguments, dict):
        unknown = sorted(set(arguments) - set(properties))
        if unknown:
            problems.append(
                f"{spec.name} has unknown field(s): {', '.join(unknown)}"
                f" (declared: {', '.join(sorted(properties)) or 'none'})"
            )
        for name, schema in properties.items():
            if name in arguments and isinstance(schema, dict):
                _check_value(spec.name, name, arguments[name], schema, problems)
    if problems:
        raise InvalidArguments(
            "; ".join(problems), "Fix the arguments to match the tool schema"
        )


def _check_value(tool: str, path: str, value: object, schema: dict, problems: list[str]) -> None:
    expected = schema.get("type")
    if expected == "integer":
        if not isinstance(value, int) or isinstance(value, bool):
            problems.append(f"{tool}.{path} must be an integer")
    elif expected == "number":
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            problems.append(f"{tool}.{path} must be a number")
    elif expected == "string":
        if not isinstance(value, str):
            problems.append(f"{tool}.{path} must be a string")
    elif expected == "boolean":
        if not isinstance(value, bool):
            problems.append(f"{tool}.{path} must be a boolean")
    elif expected == "array":
        if not isinstance(value, list):
            problems.append(f"{tool}.{path} must be an array")
        elif isinstance(schema.get("items"), dict):
            for index, item in enumerate(value):
                _check_value(tool, f"{path}[{index}]", item, schema["items"], problems)
    elif expected == "object":
        if not isinstance(value, dict):
            problems.append(f"{tool}.{path} must be an object")
        else:
            for key, subschema in schema.get("properties", {}).items():
                if key in value and isinstance(subschema, dict):
                    _check_value(tool, f"{path}.{key}", value[key], subschema, problems)
    if "enum" in schema and isinstance(value, (str, int)) and value not in schema["enum"]:
        problems.append(f"{tool}.{path} must be one of {schema['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        if isinstance(minimum, (int, float)) and value < minimum:
            problems.append(f"{tool}.{path} must be >= {minimum}")
        if isinstance(maximum, (int, float)) and value > maximum:
            problems.append(f"{tool}.{path} must be <= {maximum}")


def _empty_reason(diagnostics, prefixes: tuple[str, ...], include_archive: bool) -> EmptyReason:
    if not diagnostics.semantic_enabled:
        plain = (
            "No keyword matches. Semantic ranking is disabled, so only literal token "
            "overlap can match."
        )
    else:
        plain = "No keyword or semantic matches cleared the relevance gates."
    if not prefixes and not include_archive:
        plain += (
            " Archived history (98_Archive) was outside the scope of this query; "
            "pass include_archive=true to search it."
        )
    return EmptyReason(
        reason="no_match_in_scope",
        detail=plain,
        scope=VaultScope(prefixes=list(prefixes), include_archive=include_archive),
        suggestions=[
            "Broaden the query wording",
            "Pass include_archive=true to search archived history",
            "Check index_status() if the note was created very recently",
        ],
    )


__all__ = ["GatewayError", "ToolSpec", "build_tools", "validate_arguments"]
