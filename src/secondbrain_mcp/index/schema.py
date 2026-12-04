"""Index schema and connection handling.

``schema_version = 2`` is deliberately incompatible with the production v6
database: the two differ in what a row means (v6 has no embed-state and no model
fingerprint), so mixing them would silently corrupt retrieval. A version bump
forces a full rebuild.

Version 2 changed what a postings row *means* — script-split terms, document
titles inside the term set, df per document — without changing any column. An
index built under version 1 returns silently wrong rankings for every note the
hash-check marks unchanged, so those rows must be rebuilt, not kept. Version 3
widened the row's term set again: hyphen segments and the file stem join the
index. Same trap, same cure. Version 4 adds the document H1 as a `title` column
on every chunk — the phrase rescue needs it stored as a field, not only folded
into tokens — a new column the old tables lack.

Two columns carry the fixes for observed production defects:

``documents.embed_state``
    The old index marked a document unchanged on hash equality alone, so a run
    that failed to embed left NULL vectors that were never retried — 74 of 228
    live chunks, including every Inbox chunk, were permanently vectorless.
    ``FAILED`` makes the missing work visible and re-indexable.

``embeddings.fingerprint``
    The old index stored only a model *name*. Switching models re-embedded
    changed files and left the rest, producing an index that claimed a
    homogeneity it did not have. The fingerprint covers model, dimension,
    library revision and prefix scheme; a mismatch is refused rather than
    silently averaged.

Every SQL statement in this module is written inline as a literal and every
runtime value is bound as a parameter, so no data can reach query structure.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_VERSION = 5


def connect(db_path: Path | str) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Decided before sqlite3.connect(): the call itself creates a 0-byte file,
    # so a check afterwards would see every database as new.
    is_new = not path.exists() or path.stat().st_size == 0
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    if is_new:
        # 16KiB pages, stamped only while the file is empty — on any existing
        # file the pragma is a silent no-op (repaging needs VACUUM). It must
        # precede journal_mode=WAL: entering WAL writes the header and freezes
        # the page size.
        connection.execute("PRAGMA page_size=16384")
    # 64MiB page cache (negative = KiB) cuts 10k b-tree insert tail 24.4s -> 15.9s
    # under _write_one's b-tree inserts (acc1-before, 10k).
    connection.execute("PRAGMA cache_size=-65536")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA busy_timeout=5000")
    return connection


def initialize(db_path: Path | str, *, force: bool = False) -> sqlite3.Connection:
    connection = connect(db_path)
    if not force and _schema_ready(connection):
        return connection
    if force:
        connection.executescript(
            """
            DROP TABLE IF EXISTS postings; DROP TABLE IF EXISTS document_meta;
            DROP TABLE IF EXISTS edges;
            DROP TABLE IF EXISTS embeddings;
            DROP TABLE IF EXISTS chunks;
            DROP TABLE IF EXISTS documents;
            DROP TABLE IF EXISTS model_meta;
            DROP TABLE IF EXISTS meta;
            """
        )
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS documents (
            path TEXT PRIMARY KEY,
            content_hash TEXT NOT NULL,
            size INTEGER NOT NULL,
            mtime REAL NOT NULL,
            updated_at TEXT NOT NULL,
            embed_state TEXT NOT NULL DEFAULT 'LEXICAL_ONLY',
            active INTEGER NOT NULL DEFAULT 1
        );
        CREATE INDEX IF NOT EXISTS idx_documents_active ON documents(active);

        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY,
            path TEXT NOT NULL,
            heading TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL DEFAULT '',
            ordinal INTEGER NOT NULL,
            content TEXT NOT NULL,
            token_count INTEGER NOT NULL,
            body_chars INTEGER NOT NULL,
            active INTEGER NOT NULL DEFAULT 1
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path);
        CREATE INDEX IF NOT EXISTS idx_chunks_active ON chunks(active);

        CREATE TABLE IF NOT EXISTS postings (
            chunk_id TEXT NOT NULL,
            term TEXT NOT NULL,
            tf INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_postings_term ON postings(term);
        CREATE INDEX IF NOT EXISTS idx_postings_chunk ON postings(chunk_id);

        CREATE TABLE IF NOT EXISTS embeddings (
            chunk_id TEXT PRIMARY KEY,
            fingerprint TEXT NOT NULL,
            dim INTEGER NOT NULL,
            vector BLOB NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_embeddings_fingerprint ON embeddings(fingerprint);

        CREATE TABLE IF NOT EXISTS model_meta (
            fingerprint TEXT PRIMARY KEY,
            model_name TEXT NOT NULL,
            dim INTEGER NOT NULL,
            revision TEXT NOT NULL,
            prefix_scheme TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS document_meta (
            path TEXT PRIMARY KEY,
            status TEXT NOT NULL DEFAULT '',
            note_type TEXT NOT NULL DEFAULT '',
            tags_json TEXT NOT NULL DEFAULT '[]',
            outlinks_json TEXT NOT NULL DEFAULT '[]',
            frontmatter_json TEXT NOT NULL DEFAULT '{}'
        );
        CREATE INDEX IF NOT EXISTS idx_document_meta_status ON document_meta(status);
        CREATE INDEX IF NOT EXISTS idx_document_meta_type ON document_meta(note_type);

        CREATE TABLE IF NOT EXISTS edges (
            src TEXT NOT NULL,
            dst TEXT NOT NULL,
            dst_key TEXT NOT NULL,
            rel TEXT NOT NULL DEFAULT 'wikilink'
        );
        CREATE INDEX IF NOT EXISTS idx_edges_dst_key ON edges(dst_key, rel);
        CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src, rel);
        """
    )
    stored = get_meta(connection, "schema_version")
    if stored is not None and int(stored) != SCHEMA_VERSION:
        connection.close()
        return initialize(db_path, force=True)
    if stored != str(SCHEMA_VERSION):
        # Write the stamp only when it is missing or stale: this function runs
        # on *every* query (Searcher.search and status() both begin here), and
        # an unconditional INSERT OR REPLACE + commit turned each read into a
        # write transaction — WAL churn on every search, plus lock contention
        # against a concurrent rebuild.
        set_meta(connection, "schema_version", str(SCHEMA_VERSION))
        connection.commit()
    return connection


_CORE_TABLES = frozenset(
    {
        "meta",
        "documents",
        "chunks",
        "postings",
        "embeddings",
        "model_meta",
        "document_meta",
        "edges",
    }
)


def _schema_ready(connection: sqlite3.Connection) -> bool:
    """Fast path for read-path initialize(): skip the 45-line DDL script when
    every core table already exists and meta.schema_version matches."""
    try:
        tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        if not _CORE_TABLES.issubset(tables):
            return False
        return get_meta(connection, "schema_version") == str(SCHEMA_VERSION)
    except Exception:  # noqa: BLE001
        return False


def ensure_write_path_indexes(connection: sqlite3.Connection) -> None:
    """Create the indexes that are too expensive to build on a *read*.

    ``initialize()`` runs on every query (``Searcher.search`` and ``status()``
    both begin there), so anything it creates is a write on the read path. A
    ``CREATE INDEX IF NOT EXISTS`` looks harmless but is not: on a database
    built before the index existed it scans the table and writes a b-tree,
    which needs the SQLite writer. Under a concurrent rebuild that blocks for
    the full ``busy_timeout`` and then raises ``sqlite3.OperationalError`` —
    which is not a ``GatewayError``, so the caller only saw the SDK's opaque
    "Error executing tool". Same reason ``idx_postings_term`` is never dropped
    here: dropping is a write too.

    So the composite index lives here and is built by ``Indexer.rebuild()`` —
    the write path, and the one place that already expects to take the SQLite
    writer (the registry drives it under the ``index-rebuild`` lock). A legacy
    database opened by a read keeps its old ``idx_postings_term`` and answers
    correctly, just slower, until the next rebuild installs the covering one.

    ``Not UNIQUE``: postings has never enforced (term, chunk_id) uniqueness,
    and a legacy index holding duplicate rows must not fail to open.
    """
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_postings_term_chunk"
        " ON postings(term, chunk_id, tf)"
    )


def get_meta(connection: sqlite3.Connection, key: str) -> str | None:
    row = connection.execute(
        "SELECT value FROM meta WHERE key = ?", (key,)
    ).fetchone()
    return row["value"] if row else None


def set_meta(connection: sqlite3.Connection, key: str, value: str) -> None:
    connection.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", (key, value)
    )


def bump_generation(connection: sqlite3.Connection) -> int:
    generation = int(get_meta(connection, "generation") or 0) + 1
    set_meta(connection, "generation", str(generation))
    return generation


def schema_is_current(db_path: Path | str) -> bool:
    """Read-only probe: would opening this database with initialize() destroy data?

    False means the file is missing, not a database, carries no version stamp,
    or is stamped at a different version — any of which makes initialize() run
    its DROP-and-recreate path. Detection deliberately avoids initialize() (and
    any write): a checker that destroys what it checks is how an evaluation run
    silently wiped the serving index. This is the same rule the registry's
    staleness check follows, extracted for callers that must *refuse* rather
    than rebuild — the eval harness has no business rebuilding the live index.
    """
    path = Path(db_path)
    if not path.exists():
        return False
    try:
        connection = connect(path)
    except sqlite3.Error:
        return False
    try:
        tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        if "meta" not in tables or "documents" not in tables:
            return False
        stored = get_meta(connection, "schema_version")
        return stored is not None and int(stored) == SCHEMA_VERSION
    except (sqlite3.Error, ValueError):
        return False
    finally:
        connection.close()


def status(db_path: Path | str) -> dict:
    connection = initialize(db_path)
    try:
        total_chunks = int(
            connection.execute(
                "SELECT COUNT(*) AS n FROM chunks WHERE active = ?", (1,)
            ).fetchone()["n"]
        )
        embedded = int(
            connection.execute(
                "SELECT COUNT(*) AS n FROM embeddings"
                " WHERE chunk_id IN (SELECT id FROM chunks WHERE active = ?)",
                (1,),
            ).fetchone()["n"]
        )
        documents = int(
            connection.execute(
                "SELECT COUNT(*) AS n FROM documents WHERE active = ?", (1,)
            ).fetchone()["n"]
        )
        documents_embedded = int(
            connection.execute(
                "SELECT COUNT(*) AS n FROM documents WHERE active = ? AND embed_state = ?",
                (1, "EMBEDDED"),
            ).fetchone()["n"]
        )
        documents_failed = int(
            connection.execute(
                "SELECT COUNT(*) AS n FROM documents WHERE active = ? AND embed_state = ?",
                (1, "FAILED"),
            ).fetchone()["n"]
        )
        # Only chunks belonging to a document that *should* carry vectors count as
        # null. Lexical-only documents (file stubs, generated views) legitimately
        # have none, and counting them made the gate impossible to satisfy. A
        # FAILED document counts: its vectors are owed, not waived.
        null_required = int(
            connection.execute(
                "SELECT COUNT(*) AS n FROM chunks c"
                " JOIN documents d ON d.path = c.path"
                " WHERE c.active = 1 AND d.embed_state IN (?, ?)"
                " AND c.id NOT IN (SELECT chunk_id FROM embeddings)",
                ("EMBEDDED", "FAILED"),
            ).fetchone()["n"]
        )
        return {
            "schema_version": SCHEMA_VERSION,
            "generation": int(get_meta(connection, "generation") or 0),
            "documents": documents,
            "chunks": total_chunks,
            "embedded_chunks": embedded,
            "null_embedding_chunks": null_required,
            "lexical_only_chunks": max(0, total_chunks - embedded - null_required),
            "documents_embedded": documents_embedded,
            "documents_failed_embedding": documents_failed,
            "db_path": str(db_path),
        }
    finally:
        connection.close()
