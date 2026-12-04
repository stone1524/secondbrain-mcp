"""Incremental indexer.

Design notes tied to observed production defects:

* **Embed state is explicit.** A document is only "unchanged" when its hash
  matches *and* the work it needs is actually done. The production index tested
  the hash alone, so a run that failed to embed produced NULL vectors that were
  never retried — 74 of 228 live chunks in the real vault.
* **Scoped re-index never deactivates documents it did not visit.** Deactivation
  is driven by file existence, not by set membership in the current run, so a
  partial run cannot silently drop rows.
* **The model fingerprint is written with the vectors.** A mismatch triggers a
  vector rebuild instead of producing an index that mixes two vector spaces.
* **A document that needs no work converges.** An empty note writes zero chunks
  by design, so its row is stamped ``embed_state = 'EMPTY'`` — without that
  stamp the zero-chunks completeness check re-processed the note on every run.
* **Deactivation compares exact on-disk spellings.** ``Path.exists()`` matches
  any casing on NTFS, so after a case-only rename the old row stayed active
  next to the new one — one file, two identities, df doubled.
* Documents are written one at a time; the whole changed set is never held in
  memory.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ..core.policy import (
    ARCHIVE_DIRNAME_KEY,
    IndexDecision,
    NotePath,
    VaultPathError,
    Zone,
    index_decision,
    read_allowed,
)
from .embed import Embedder, EmbedderUnavailable, FastEmbedEmbedder, LexicalOnlyEmbedder
from .graph import encode_document_meta, extract_edges
from .schema import (
    bump_generation,
    ensure_write_path_indexes,
    get_meta,
    initialize,
    set_meta,
)
from .text import chunk_note

MARKDOWN_SUFFIX = ".md"
_WATERMARK_PRUNE_NAMES = frozenset({".obsidian", "95_private", ".git"})


def vault_dir_watermark(vault_root: Path) -> str:
    """Fast directory-level watermark (dir_count:max_mtime_ns) over non-private
    indexable subtrees. Detects external file creates/deletes/renames in O(dirs)
    (~0.2ms) without descending into 95_Private, .obsidian, .git, or 98_Archive/Auto."""
    root = Path(vault_root)
    try:
        max_mtime = root.stat().st_mtime_ns
    except OSError:
        return "0:0"
    dir_count = 1
    stack: list[tuple[Path, str]] = [(root, "")]
    auto_prefix = f"{ARCHIVE_DIRNAME_KEY}/auto"
    while stack:
        current, rel_prefix = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                    low = entry.name.lower()
                    if low in _WATERMARK_PRUNE_NAMES or low.startswith("."):
                        continue
                    rel = f"{rel_prefix}/{low}" if rel_prefix else low
                    if rel == auto_prefix:
                        continue
                    try:
                        mtime = entry.stat(follow_symlinks=False).st_mtime_ns
                    except OSError:
                        continue
                    dir_count += 1
                    max_mtime = max(max_mtime, mtime)
                    stack.append((Path(entry.path), rel))
        except OSError:
            continue
    return f"{dir_count}:{max_mtime}"


@dataclass(slots=True)
class IndexReport:
    indexed: int = 0
    unchanged: int = 0
    skipped: int = 0
    vanished: int = 0
    deactivated: int = 0
    chunks: int = 0
    embedded_chunks: int = 0
    embedding_failures: int = 0
    embed_error: str | None = None
    generation: int = 0
    details: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "indexed": self.indexed,
            "unchanged": self.unchanged,
            "skipped": self.skipped,
            "vanished": self.vanished,
            "deactivated": self.deactivated,
            "chunks": self.chunks,
            "embedded_chunks": self.embedded_chunks,
            "embedding_failures": self.embedding_failures,
            "embed_error": self.embed_error,
            "generation": self.generation,
            **self.details,
        }


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _walk(root: Path) -> list[Path]:
    files: list[Path] = []
    for directory, dirnames, filenames in os.walk(root):
        # The policy makes the real decision; skipping dot-directories here only
        # keeps the walk cheap. Lowercased because Windows is case-insensitive.
        dirnames[:] = [name for name in dirnames if not name.startswith(".")]
        for name in filenames:
            if name.lower().endswith(MARKDOWN_SUFFIX):
                files.append(Path(directory) / name)
    return files


def _chunk_id(rel: str, ordinal: int) -> str:
    return hashlib.sha256(f"{rel}#{ordinal}".encode()).hexdigest()[:32]


@dataclass(slots=True)
class _ScanSnapshot:
    """One preloaded copy of the completeness inputs.

    The warm scan asked the database two point queries per note — 20k executes
    for 10k notes, about 60% of a 37s warm scan measured under cProfile
    (tmp/round9). One sequential read of each small table replaces them with
    dict lookups. The scan phase writes nothing, so the copy stays consistent
    from preload until _write_one begins; _is_complete rebuilds it on demand
    when no snapshot is supplied, keeping standalone calls correct.
    """

    documents: dict[str, tuple[str, int, str, int, float]]  # path -> (content_hash, active, embed_state, size, mtime)
    chunk_counts: dict[str, int]  # path -> live (active=1) chunk count
    embed_gaps: dict[str, int]  # path -> live chunks without an embedding
    meta_paths: set[str] = field(default_factory=set)  # paths present in document_meta


class Indexer:
    def __init__(
        self,
        vault_root: Path | str,
        db_path: Path | str,
        *,
        embedder: Embedder | None = None,
    ):
        self.vault_root = Path(vault_root).resolve()
        self.db_path = Path(db_path)
        self.embedder = embedder or LexicalOnlyEmbedder()

    @property
    def has_semantic_backend(self) -> bool:
        return not isinstance(self.embedder, LexicalOnlyEmbedder)

    def rebuild(self, *, force: bool = False, include_archive: bool = False) -> IndexReport:
        connection = initialize(self.db_path, force=force)
        report = IndexReport()
        try:
            self._reconcile_model(connection, report)
            visited: set[str] = set()
            pending = self._scan(connection, report, visited, force=force, include_archive=include_archive)
            for item in pending:
                self._write_one(connection, item, report)
            report.deactivated = self._deactivate_vanished(connection, visited)
            # Write-path DDL, not read-path DDL: `initialize()` runs on every
            # query and must never create an index (see the function's
            # docstring). This rebuild holds the index-rebuild lock and has
            # just finished writing postings, so one scan builds the covering
            # index that every later query reads.
            ensure_write_path_indexes(connection)
            if include_archive:
                set_meta(connection, "archive_indexed", "1")
            set_meta(connection, "dir_watermark", vault_dir_watermark(self.vault_root))
            report.generation = bump_generation(connection)
            connection.commit()
            return report
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    # ---------- model consistency ----------

    def _reconcile_model(self, connection: sqlite3.Connection, report: IndexReport) -> None:
        if not self.has_semantic_backend:
            return
        stored = get_meta(connection, "model_fingerprint")
        try:
            active = self.embedder.info.fingerprint
        except EmbedderUnavailable:
            # A lazily-loaded backend that cannot load has no real fingerprint;
            # the per-document encode failures below carry the state instead.
            return
        if stored and stored != active:
            if (
                isinstance(self.embedder, FastEmbedEmbedder)
                and self.embedder._model is None
                and self.embedder.degraded_reason is None
            ):
                # The fingerprint came from the known-dims table, not from a
                # loaded session: deleting stored vectors on a table-only
                # fingerprint would destroy the index if the table entry were
                # ever wrong. The first encode re-probes the real dim and
                # either writes under the verified fingerprint or fails loud
                # with the stored vectors intact.
                report.details["vectors_dropped"] = (
                    "model fingerprint changed (deferred to first encode)"
                )
                return
            connection.execute("DELETE FROM embeddings")
            connection.commit()
            report.details["vectors_dropped"] = "model fingerprint changed"

    # ---------- scan ----------

    def _scan(
        self,
        connection: sqlite3.Connection,
        report: IndexReport,
        visited: set[str],
        *,
        force: bool = False,
        include_archive: bool = False,
    ) -> list[dict]:
        pending: list[dict] = []
        snapshot = None if force else self._load_snapshot(connection)
        for file in _walk(self.vault_root):
            try:
                note = NotePath.from_resolved_root(self.vault_root, file)
            except ValueError:
                report.skipped += 1
                continue
            decision = index_decision(note.key)
            if decision is IndexDecision.SKIP:
                # The archive is skipped because it is history, but a caller
                # that asked for it must get real hits. Indexed lexically only:
                # 860 machine-written session artifacts are not worth embedding,
                # and keyword matching already answers "what did I decide about
                # X back then".
                if not (include_archive and note.zone is Zone.ARCHIVE):
                    report.skipped += 1
                    # Out of scope but present on disk: mark it visited so the
                    # deactivation set-difference below does not read a scope
                    # this run chose not to index as vanished work — which used
                    # to cost a second full-vault walk on every default
                    # increment that followed an include_archive one (round-8
                    # M3). Deactivation semantics are untouched: a skipped file
                    # that is genuinely gone is not walked, hence not visited.
                    visited.add(note.rel)
                    continue
                # 98_Archive/Auto is Zone.GENERATED (skipped above); real archived
                # history (Review, Superseded, etc.) gets full hybrid embeddings.
                decision = IndexDecision.INDEX
            if not force and snapshot is not None:
                row = snapshot.documents.get(note.rel)
                if (
                    row is not None
                    and row[1] == 1
                    and note.rel in snapshot.meta_paths
                ):
                    try:
                        st = os.stat(file)
                    except FileNotFoundError:
                        report.vanished += 1
                        continue
                    if (
                        row[3] == st.st_size
                        and row[4] == st.st_mtime
                        and self._is_complete(
                            connection, note.rel, row[0], decision, snapshot
                        )
                    ):
                        visited.add(note.rel)
                        report.unchanged += 1
                        continue
            try:
                payload = file.read_bytes()
            except FileNotFoundError:
                # Moved between the walk and the read (the nightly archiver runs
                # just before the indexer); the next run picks it up.
                report.vanished += 1
                continue

            visited.add(note.rel)
            content_hash = sha256_bytes(payload)
            if (
                not force
                and snapshot is not None
                and note.rel in snapshot.meta_paths
                and self._is_complete(
                    connection, note.rel, content_hash, decision, snapshot
                )
            ):
                report.unchanged += 1
                continue
            # No content in `pending`: only the path and the indexing decision.
            # Collecting the decoded text here held the whole changed set — on a
            # first build or force rebuild, the entire vault — in memory at
            # once; _write_one re-reads each file when it is that file's turn.
            pending.append(
                {
                    "rel": note.rel,
                    "decision": decision,
                }
            )
        report.details["visited"] = len(visited)
        return pending

    def _load_snapshot(self, connection: sqlite3.Connection) -> _ScanSnapshot:
        documents = {
            row["path"]: (
                row["content_hash"],
                row["active"],
                row["embed_state"],
                row["size"],
                row["mtime"],
            )
            for row in connection.execute(
                "SELECT path, content_hash, active, embed_state, size, mtime FROM documents"
            )
        }
        chunk_counts = {
            row["path"]: row["n"]
            for row in connection.execute(
                "SELECT path, COUNT(*) AS n FROM chunks WHERE active = 1"
                " GROUP BY path"
            )
        }
        embed_gaps: dict[str, int] = {}
        if self.has_semantic_backend:
            embed_gaps = {
                row["path"]: row["n"]
                for row in connection.execute(
                    "SELECT path, COUNT(*) AS n FROM chunks WHERE active = 1"
                    " AND id NOT IN (SELECT chunk_id FROM embeddings) GROUP BY path"
                )
            }
        meta_paths = {
            row["path"]
            for row in connection.execute("SELECT path FROM document_meta")
        }
        return _ScanSnapshot(
            documents=documents,
            chunk_counts=chunk_counts,
            embed_gaps=embed_gaps,
            meta_paths=meta_paths,
        )

    def _is_complete(
        self,
        connection: sqlite3.Connection,
        rel: str,
        content_hash: str,
        decision: IndexDecision,
        snapshot: _ScanSnapshot | None = None,
    ) -> bool:
        if snapshot is None:
            snapshot = self._load_snapshot(connection)
        row = snapshot.documents.get(rel)
        if row is None or row[0] != content_hash or row[1] != 1:
            return False
        live_chunks = snapshot.chunk_counts.get(rel, 0)
        if row[2] == "EMPTY":
            # Written for a note that produces no chunks at all — chunk_note("")
            # returns [] for an empty note by design. The stamp is only trusted
            # when the chunk count agrees: it can only grow once the hash
            # changes, but a hand-edited database injecting EMPTY next to live
            # chunks used to early-return here and never heal (round-8 M4).
            return live_chunks == 0
        if live_chunks == 0:
            return False
        if decision is IndexDecision.LEXICAL_ONLY or not self.has_semantic_backend:
            return True
        # A document that was committed while embedding was unavailable must be
        # re-processed; a hash-only test made the gap permanent in production.
        return snapshot.embed_gaps.get(rel, 0) == 0

    # ---------- write ----------

    def _write_one(self, connection: sqlite3.Connection, item: dict, report: IndexReport) -> None:
        rel = item["rel"]
        # Read at write time, not at scan time: pending carries no content. The
        # hash and mtime are recomputed from the bytes actually indexed, so the
        # completeness bookkeeping can never stamp a file it did not read.
        try:
            payload = (self.vault_root / rel).read_bytes()
        except FileNotFoundError:
            # Moved between the scan and this write (the nightly archiver runs
            # just before the indexer); the next run picks it up.
            report.vanished += 1
            return
        except OSError as error:
            report.skipped += 1
            report.details.setdefault("read_errors", []).append(f"{rel}: {error}")
            return
        content = payload.decode("utf-8", errors="replace")
        content_hash = sha256_bytes(payload)
        try:
            mtime = (self.vault_root / rel).stat().st_mtime
        except FileNotFoundError:
            # The same archiver race the read above defends against, one system
            # call later: the file existed for read_bytes and was gone for stat.
            # Counting it vanished (the next run picks it up) instead of letting
            # the exception abort the loop, which rolled back every completed
            # write of the run — including files whose embedding already ran.
            report.vanished += 1
            return
        chunks = chunk_note(content, filename=Path(rel).stem)
        self._delete_document_rows(connection, rel)

        inserted: list[tuple[str, str]] = []
        for chunk in chunks:
            chunk_id = _chunk_id(rel, chunk.ordinal)
            connection.execute(
                "INSERT INTO chunks(id, path, heading, title, ordinal, content,"
                " token_count, body_chars, active) VALUES(?, ?, ?, ?, ?, ?, ?, ?, 1)",
                (
                    chunk_id,
                    rel,
                    chunk.heading,
                    chunk.title,
                    chunk.ordinal,
                    chunk.content,
                    chunk.token_count,
                    chunk.body_chars,
                ),
            )
            # Postings come from the chunk's own tokenization. Re-deriving tokens
            # from (heading, content) here dropped the document title — the title
            # of an H1-over-H2 note lives in neither field — so the note stayed
            # unfindable by its own name even though its token_count counted it.
            # One executemany per chunk instead of one execute per posting: a
            # long note's postings run to thousands of rows, and each
            # Python->SQLite call boundary dominated the write loop.
            if chunk.term_frequencies:
                connection.executemany(
                    "INSERT INTO postings(chunk_id, term, tf) VALUES(?, ?, ?)",
                    [
                        (chunk_id, term, frequency)
                        for term, frequency in chunk.term_frequencies
                    ],
                )
            inserted.append((chunk_id, chunk.content))

        embed_state = "LEXICAL_ONLY"
        if not chunks:
            # A note whose every line is blank yields no chunks by design; the
            # EMPTY stamp is what lets _is_complete converge on it instead of
            # re-processing it on every run.
            embed_state = "EMPTY"
        elif item["decision"] is IndexDecision.INDEX and inserted and self.has_semantic_backend:
            embed_state = self._embed(connection, inserted, report)

        connection.execute(
            "INSERT OR REPLACE INTO documents(path, content_hash, size, mtime,"
            " updated_at, embed_state, active) VALUES(?, ?, ?, ?, ?, ?, 1)",
            (
                rel,
                content_hash,
                len(payload),
                mtime,
                datetime.fromtimestamp(mtime, timezone.utc).isoformat(),
                embed_state,
            ),
        )
        status, note_type, tags_json, outlinks_json, frontmatter_json = (
            encode_document_meta(content)
        )
        connection.execute(
            "INSERT OR REPLACE INTO document_meta(path, status, note_type,"
            " tags_json, outlinks_json, frontmatter_json) VALUES(?, ?, ?, ?, ?, ?)",
            (rel, status, note_type, tags_json, outlinks_json, frontmatter_json),
        )
        edge_rows = extract_edges(rel, content)
        if edge_rows:
            connection.executemany(
                "INSERT INTO edges(src, dst, dst_key, rel) VALUES(?, ?, ?, ?)",
                edge_rows,
            )
        report.indexed += 1
        report.chunks += len(chunks)
        report.details.setdefault("embed_state", {})
        report.details["embed_state"][embed_state] = (
            report.details["embed_state"].get(embed_state, 0) + 1
        )

    def _delete_document_rows(self, connection: sqlite3.Connection, rel: str) -> None:
        connection.execute(
            "DELETE FROM postings WHERE chunk_id IN"
            " (SELECT id FROM chunks WHERE path = ?)",
            (rel,),
        )
        connection.execute(
            "DELETE FROM embeddings WHERE chunk_id IN"
            " (SELECT id FROM chunks WHERE path = ?)",
            (rel,),
        )
        connection.execute("DELETE FROM chunks WHERE path = ?", (rel,))
        connection.execute("DELETE FROM document_meta WHERE path = ?", (rel,))
        connection.execute("DELETE FROM edges WHERE src = ?", (rel,))

    def _embed(
        self,
        connection: sqlite3.Connection,
        inserted: list[tuple[str, str]],
        report: IndexReport,
    ) -> str:
        chunk_ids = [item[0] for item in inserted]
        contents = [item[1] for item in inserted]
        try:
            vectors = self.embedder.encode_passages(contents)
        except Exception as error:  # noqa: BLE001 - a backend crash must not abort the run
            # One document failing must not abort the run; the FAILED state makes
            # the gap visible and the next pass retries it.
            report.embedding_failures += 1
            report.embed_error = str(error)
            return "FAILED"

        fingerprint = self.embedder.info.fingerprint
        dim = self.embedder.info.dim
        for chunk_id, vector in zip(chunk_ids, vectors, strict=False):
            connection.execute(
                "INSERT OR REPLACE INTO embeddings(chunk_id, fingerprint, dim, vector)"
                " VALUES(?, ?, ?, ?)",
                (chunk_id, fingerprint, dim, bytes(vector.astype("float32").tobytes())),
            )
            report.embedded_chunks += 1
        connection.execute(
            "INSERT OR REPLACE INTO model_meta(fingerprint, model_name, dim, revision,"
            " prefix_scheme, created_at) VALUES(?, ?, ?, ?, ?, ?)",
            (
                fingerprint,
                self.embedder.info.name,
                dim,
                self.embedder.info.revision,
                self.embedder.info.prefix_scheme,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        set_meta(connection, "model_fingerprint", fingerprint)
        return "EMBEDDED"

    # ---------- deactivation ----------

    def _deactivate_vanished(
        self, connection: sqlite3.Connection, visited: set[str]
    ) -> int:
        """Retire documents whose exact spelling no longer exists on disk.

        Presence is compared against the walk's on-disk spellings, not against
        ``Path.exists()``: NTFS matches any casing, so after a case-only rename
        (GARDEN.md -> garden.md) an exists() probe kept the old row active while
        the new spelling was written as a second row — one file, two identities.
        A spelling absent from the walk has been deleted or renamed away; either
        way the stored spelling is stale. Membership in ``visited`` stays as the
        guard for rows this run saw and wrote, so a partial run can never
        deactivate rows it did not look at. Skipped-but-present files count as
        visited (they were seen on disk; the run merely chose not to index
        them), so the walk runs only when some active row truly was not seen —
        the every-note-unchanged run pays nothing, and neither does the default
        increment that follows an include_archive one.
        """
        rows = connection.execute(
            "SELECT path FROM documents WHERE active = 1"
        ).fetchall()
        stale = [row["path"] for row in rows if row["path"] not in visited]
        if not stale:
            return 0
        present = {
            file.relative_to(self.vault_root).as_posix() for file in _walk(self.vault_root)
        }
        deactivated = 0
        for rel in stale:
            if rel in present:
                continue
            connection.execute("UPDATE chunks SET active = 0 WHERE path = ?", (rel,))
            connection.execute("UPDATE documents SET active = 0 WHERE path = ?", (rel,))
            connection.execute(
                "DELETE FROM postings WHERE chunk_id IN"
                " (SELECT id FROM chunks WHERE path = ?)",
                (rel,),
            )
            connection.execute(
                "DELETE FROM embeddings WHERE chunk_id IN"
                " (SELECT id FROM chunks WHERE path = ?)",
                (rel,),
            )
            connection.execute("DELETE FROM document_meta WHERE path = ?", (rel,))
            connection.execute("DELETE FROM edges WHERE src = ?", (rel,))
            deactivated += 1
        return deactivated


    def backfill_document_meta(self) -> IndexReport:
        """Fill ``document_meta`` rows for active documents that lack them —
        the in-place upgrade path for a database written before the table
        existed. Reads current disk content but never re-chunks or re-embeds;
        a path that is private or cannot be read gets an empty row so the
        count converges (the missing-row probe would otherwise re-trigger
        every search). Bumps generation so every per-index-state cache
        invalidates."""
        connection = initialize(self.db_path)
        report = IndexReport()
        try:
            rows = connection.execute(
                "SELECT d.path FROM documents d"
                " LEFT JOIN document_meta m ON m.path = d.path"
                " WHERE d.active = 1 AND m.path IS NULL"
            ).fetchall()
            filled = 0
            for row in rows:
                rel = row["path"]
                if not read_allowed(rel):
                    # Never read through the private boundary, even to index
                    # a row some non-gateway writer left behind.
                    content = ""
                else:
                    try:
                        content = (self.vault_root / rel).read_text(
                            encoding="utf-8", errors="replace"
                        )
                    except OSError:
                        content = ""
                status, note_type, tags_json, outlinks_json, frontmatter_json = (
                    encode_document_meta(content)
                )
                connection.execute(
                    "INSERT OR REPLACE INTO document_meta(path, status, note_type,"
                    " tags_json, outlinks_json, frontmatter_json)"
                    " VALUES(?, ?, ?, ?, ?, ?)",
                    (rel, status, note_type, tags_json, outlinks_json, frontmatter_json),
                )
                connection.execute("DELETE FROM edges WHERE src = ?", (rel,))
                edge_rows = extract_edges(rel, content)
                if edge_rows:
                    connection.executemany(
                        "INSERT INTO edges(src, dst, dst_key, rel) VALUES(?, ?, ?, ?)",
                        edge_rows,
                    )
                filled += 1
            report.details["meta_backfilled"] = filled
            if filled:
                report.generation = bump_generation(connection)
            else:
                stored = get_meta(connection, "generation")
                report.generation = int(stored) if stored else 0
            connection.commit()
            return report
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def rebuild_paths(
        self, paths: list[str], *, include_archive: bool = False
    ) -> IndexReport:
        """Re-index exactly the given vault-relative paths — the targeted arm
        of the per-path dirty markers. A path whose file is gone retires its
        rows; a path that left index scope (e.g. moved into the archive while
        archive rows were never requested) retires them too. The caller
        (registry._ensure_index) holds the index-rebuild lock and has already
        verified the schema stamp, so this never runs against a database the
        read path would refuse. Bumps generation so every per-index-state
        cache invalidates."""
        connection = initialize(self.db_path)
        report = IndexReport()
        try:
            self._reconcile_model(connection, report)
            for rel in paths:
                if not rel:
                    continue
                file = self.vault_root / rel
                if not file.is_file():
                    report.vanished += 1
                    report.deactivated += self._deactivate_one(connection, rel)
                    continue
                try:
                    note = NotePath.from_resolved_root(self.vault_root, file)
                except (VaultPathError, ValueError):
                    report.skipped += 1
                    continue
                if note.rel != rel:
                    # Case-only rename (NTFS answers to any casing): the
                    # requested spelling is stale even though the file exists
                    # under it — retire its row so one file keeps one identity.
                    report.deactivated += self._deactivate_one(connection, rel)
                decision = index_decision(note.key)
                if decision is IndexDecision.SKIP:
                    # The archive arm mirrors rebuild(): a caller that asked
                    # for archived history gets lexical rows for it; anything
                    # else that left index scope just retires its rows.
                    if not (include_archive and note.zone is Zone.ARCHIVE):
                        report.skipped += 1
                        report.deactivated += self._deactivate_one(
                            connection, note.rel
                        )
                        continue
                    decision = IndexDecision.INDEX
                self._write_one(
                    connection, {"rel": note.rel, "decision": decision}, report
                )
            report.details["visited"] = len([path for path in paths if path])
            set_meta(connection, "dir_watermark", vault_dir_watermark(self.vault_root))
            report.generation = bump_generation(connection)
            connection.commit()
            return report
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _deactivate_one(self, connection: sqlite3.Connection, rel: str) -> int:
        """Retire one document's rows by exact spelling — the targeted-path
        sibling of ``_deactivate_vanished``'s set-difference pass. Same row
        discipline: chunks/documents flip active, postings/embeddings and
        document_meta rows are deleted."""
        row = connection.execute(
            "SELECT active FROM documents WHERE path = ?", (rel,)
        ).fetchone()
        if row is None or row["active"] == 0:
            return 0
        connection.execute("UPDATE chunks SET active = 0 WHERE path = ?", (rel,))
        connection.execute("UPDATE documents SET active = 0 WHERE path = ?", (rel,))
        connection.execute(
            "DELETE FROM postings WHERE chunk_id IN"
            " (SELECT id FROM chunks WHERE path = ?)",
            (rel,),
        )
        connection.execute(
            "DELETE FROM embeddings WHERE chunk_id IN"
            " (SELECT id FROM chunks WHERE path = ?)",
            (rel,),
        )
        connection.execute("DELETE FROM document_meta WHERE path = ?", (rel,))
        connection.execute("DELETE FROM edges WHERE src = ?", (rel,))
        return 1


def index_vault(
    vault_root: Path | str,
    db_path: Path | str,
    *,
    embedder: Embedder | None = None,
    force: bool = False,
    include_archive: bool = False,
) -> IndexReport:
    return Indexer(vault_root, db_path, embedder=embedder).rebuild(
        force=force, include_archive=include_archive
    )
