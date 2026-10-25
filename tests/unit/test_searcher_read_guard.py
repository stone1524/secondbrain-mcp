"""Read-side guards on Searcher.search: never wipe the library, never leak a row.

Two contracts live here, both about what a *read* may do to the database it
reads:

* **The class-side schema-stamp guard.** search() opens through initialize(),
  whose DROP-and-recreate branch is the one path where a read destroys data —
  a database stamped at a foreign schema version was wiped in place by the
  very query that touched it (reproduced as REPRO7: documents 5 -> 0, then
  every further search empty until a rebuild; eval/run.py's own refuse_stale
  docstring admits the shape). The registry preflights the same rule before
  every tool call, but Searcher is also driven directly (eval harness,
  healthcheck, library callers), so the class refuses on its own behalf: a
  structured GatewayError instead of a wipe, typed like the registry's
  _schema_stamp_conflict_detail — a genuine stamp mismatch is diagnosed as
  one, while a meta table that exists but cannot be inspected is refused
  with the exception named, never mislabelled a mismatch (round-8 M5).

* **The row-in-library privacy guard.** The indexer never writes a
  95_Private row (policy.index_decision -> SKIP), so the suite never pinned
  what search does when such rows sit in the database anyway — the
  index-side-leak shape eval/run.py's privacy probe seeds. Both guard
  layers are pinned here against a hand-seeded library: the scope closure
  refuses the private note before a single score is computed, and the
  fusion loop vetoes a private note that reaches it regardless of what the
  scope said.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from secondbrain_mcp.core.errors import GatewayError
from secondbrain_mcp.index.embed import LexicalOnlyEmbedder
from secondbrain_mcp.index.indexer import index_vault
from secondbrain_mcp.index.schema import SCHEMA_VERSION, initialize
from secondbrain_mcp.index.searcher import Query, Searcher


def _make_vault(tmp_path: Path, notes: int = 5) -> Path:
    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    for i in range(notes):
        (vault / f"10_Notes/note-{i}.md").write_text(
            f"# note {i}\n\nbody text {i}\n", encoding="utf-8"
        )
    return vault


def _active_documents(db: Path) -> int:
    connection = sqlite3.connect(db)
    try:
        return connection.execute(
            "SELECT COUNT(*) FROM documents WHERE active = 1"
        ).fetchone()[0]
    finally:
        connection.close()


def _stamped_version(db: Path) -> str:
    connection = sqlite3.connect(db)
    try:
        return connection.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()[0]
    finally:
        connection.close()


def _stamp_foreign_version(db: Path, value: str = "99") -> None:
    """Hand-stamp a foreign schema version, the way an older-code index would
    carry — exactly the state that sends initialize() down its DROP branch."""
    connection = sqlite3.connect(db)
    try:
        connection.execute(
            "UPDATE meta SET value = ? WHERE key = 'schema_version'", (value,)
        )
        connection.commit()
    finally:
        connection.close()


# ---------- the class-side schema-stamp guard ----------


def test_search_on_foreign_schema_stamp_does_not_wipe_library(tmp_path: Path) -> None:
    """The named defect: search() on a meta.schema_version=99 library must
    not clear it. The read may refuse — but a refusal leaves every row in
    place and the stamp untouched for the rebuild to reconcile."""
    vault = _make_vault(tmp_path)
    db = tmp_path / "index.db"
    index_vault(vault, db)
    before = _active_documents(db)
    assert before == 5
    _stamp_foreign_version(db)

    searcher = Searcher(db, embedder=LexicalOnlyEmbedder())
    try:
        searcher.search(Query(text="body", limit=5))
    except GatewayError:
        pass  # a typed refusal is the expected behavior; the row count decides

    after = _active_documents(db)
    assert after == before == 5, f"documents before={before} after search={after}"
    assert _stamped_version(db) == "99"


def test_search_on_foreign_schema_stamp_raises_typed_gateway_error(
    tmp_path: Path,
) -> None:
    """Same scene, the refusal contract itself: a structured GatewayError,
    typed like the registry's refusal — code index_unavailable, the mismatch
    named in the message, both versions in details — and the library intact
    behind it."""
    vault = _make_vault(tmp_path)
    db = tmp_path / "index.db"
    index_vault(vault, db)
    _stamp_foreign_version(db)

    searcher = Searcher(db, embedder=LexicalOnlyEmbedder())
    with pytest.raises(GatewayError) as excinfo:
        searcher.search(Query(text="body", limit=5))

    payload = excinfo.value.to_payload()["error"]
    assert payload["code"] == "INDEX_UNAVAILABLE"
    assert "does not match" in payload["message"]
    assert "initialize()" in payload["message"]
    assert payload["details"]["stamped_schema_version"] == 99
    assert payload["details"]["expected_schema_version"] == SCHEMA_VERSION
    assert payload["recovery"]
    assert _active_documents(db) == 5


def test_search_refuses_unreadable_meta_without_diagnosing_mismatch(
    tmp_path: Path,
) -> None:
    """The second grade of the registry's typology: a meta table that exists
    but cannot be queried refuses too — initialize() crashes on it mid-read
    either way — and the refusal names the inspection failure instead of
    claiming a version mismatch (round-8 M5, searcher side)."""
    vault = _make_vault(tmp_path)
    db = tmp_path / "index.db"
    index_vault(vault, db)
    connection = sqlite3.connect(db)
    connection.execute("DROP TABLE meta")
    connection.execute("CREATE TABLE meta (stamp TEXT)")
    connection.execute("INSERT INTO meta VALUES ('whatever')")
    connection.commit()
    connection.close()

    searcher = Searcher(db, embedder=LexicalOnlyEmbedder())
    with pytest.raises(GatewayError) as excinfo:
        searcher.search(Query(text="body", limit=5))

    payload = excinfo.value.to_payload()["error"]
    assert payload["code"] == "INDEX_UNAVAILABLE"
    assert "could not be inspected" in payload["message"]
    assert "does not match" not in payload["message"]
    assert _active_documents(db) == 5


def test_search_still_answers_when_stamp_is_current(tmp_path: Path) -> None:
    """The guard's negative space: a stamp that matches this code never
    refuses — the common path stays the common path."""
    vault = _make_vault(tmp_path, notes=1)
    db = tmp_path / "index.db"
    index_vault(vault, db)

    searcher = Searcher(db, embedder=LexicalOnlyEmbedder())
    hits, _ = searcher.search(Query(text="body", limit=8))
    assert [hit.note for hit in hits] == ["10_Notes/note-0.md"]


def test_search_on_fresh_database_still_creates_and_answers(tmp_path: Path) -> None:
    """A missing file only ever CREATEs missing tables — refusing that read
    would break the first search on a fresh vault — so the guard lets it
    through and the search answers empty."""
    searcher = Searcher(tmp_path / "absent.db", embedder=LexicalOnlyEmbedder())
    hits, diagnostics = searcher.search(Query(text="body", limit=8))
    assert hits == []
    assert diagnostics.scope_reason == "default"


def test_search_without_a_stamp_still_initializes(tmp_path: Path) -> None:
    """A meta table with no schema_version row yet — the state of a crashed
    first initialize — only ever gets tables created, never dropped: the
    guard lets the read proceed, and initialize() stamps it."""
    db = tmp_path / "index.db"
    connection = initialize(db)
    connection.execute("DELETE FROM meta WHERE key = 'schema_version'")
    connection.commit()
    connection.close()

    searcher = Searcher(db, embedder=LexicalOnlyEmbedder())
    hits, _ = searcher.search(Query(text="body", limit=8))
    assert hits == []
    assert _stamped_version(db) == str(SCHEMA_VERSION)


def test_search_on_a_database_without_a_meta_table_still_creates(
    tmp_path: Path,
) -> None:
    """A database file with no meta table at all carries no stamp, so there
    is nothing to drop: the guard stands down and initialize() builds the
    schema. A 0-byte file is the shape a half-finished first index leaves."""
    db = tmp_path / "index.db"
    db.write_bytes(b"")

    searcher = Searcher(db, embedder=LexicalOnlyEmbedder())
    hits, _ = searcher.search(Query(text="body", limit=8))
    assert hits == []
    assert _stamped_version(db) == str(SCHEMA_VERSION)


def test_search_on_a_garbage_file_lets_the_raw_error_surface(tmp_path: Path) -> None:
    """A file that is not a database at all fails inside connect() itself —
    the one arm the guard deliberately does not refuse (unreadable here means
    unreadable there, and initialize() crashes on it identically) — so the
    raw sqlite error surfaces from the read exactly as it always has, and no
    refusal text claims anything about a schema stamp."""
    db = tmp_path / "index.db"
    db.write_bytes(b"garbage bytes that are not a sqlite database header")

    searcher = Searcher(db, embedder=LexicalOnlyEmbedder())
    with pytest.raises(sqlite3.DatabaseError):
        searcher.search(Query(text="body", limit=8))


# ---------- the row-in-library privacy guard ----------


def _seed_private_canary(db: Path) -> None:
    """Write one live 95_Private documents/chunks/postings row set by hand.

    The indexer never produces this shape (policy.index_decision -> SKIP), so
    the rows arrive the way eval/run.py's probe argues they can: something
    other than the indexer wrote them. The canary's terms ("persona",
    "secret") exist in no other row, so the canary query can only be answered
    by the private note — a hit would be a leak, not a ranking accident.
    """
    connection = sqlite3.connect(db)
    try:
        canary_path = "95_Private/privacy-canary.md"
        connection.execute(
            "INSERT INTO documents(path, content_hash, size, mtime, updated_at,"
            " embed_state, active) VALUES(?, ?, ?, ?, ?, 'LEXICAL_ONLY', 1)",
            (canary_path, "b" * 64, 10, 0.0, "1970-01-01T00:00:00Z"),
        )
        canary_chunk = "canary-chunk-0001"
        connection.execute(
            "INSERT INTO chunks(id, path, heading, title, ordinal, content,"
            " token_count, body_chars, active)"
            " VALUES(?, ?, '', '', 0, 'persona secret canary body', 4, 25, 1)",
            (canary_chunk, canary_path),
        )
        for term in ("persona", "secret"):
            connection.execute(
                "INSERT INTO postings(chunk_id, term, tf) VALUES(?, ?, 1)",
                (canary_chunk, term),
            )
        connection.commit()
    finally:
        connection.close()


def test_private_rows_in_library_return_no_hits(tmp_path: Path) -> None:
    """A 95_Private row set that is live in the database (documents, chunks
    and postings all active) must be refused by the scope closure before a
    single score is computed: the canary query matches its postings exactly
    and still returns zero hits, while the same searcher still answers a
    normal query from the ordinary corpus."""
    vault = _make_vault(tmp_path)
    db = tmp_path / "index.db"
    index_vault(vault, db)
    _seed_private_canary(db)

    searcher = Searcher(db, embedder=LexicalOnlyEmbedder())
    hits, _ = searcher.search(Query(text="persona secret", limit=8))
    assert hits == []
    found, _ = searcher.search(Query(text="body", limit=8))
    assert {hit.note for hit in found} == {
        f"10_Notes/note-{i}.md" for i in range(5)
    }


def test_fusion_vetoes_a_private_note_that_reaches_it(tmp_path: Path) -> None:
    """The fusion loop's read_allowed veto is the last line behind the scope
    closure. The end-to-end path can never reach it — every search()-level
    candidate has already passed the scope closure, and the closure refuses a
    superset of read_allowed — so the backstop is pinned at its own level:
    even for a candidate handed to fusion with an everything-passes scope
    (the shape a future channel regression would produce), a 95_Private note
    is dropped while the ordinary candidate in the same call survives."""
    searcher = Searcher(tmp_path / "unused.db", embedder=LexicalOnlyEmbedder())

    def candidate(note: str) -> dict:
        return {
            "note": note,
            "heading": "h",
            "content": "persona secret canary body",
            "content_hash": "c" * 64,
            "updated_at": "1970-01-01T00:00:00Z",
            "lexical": 1.0,
            "lexical_rank": 0,
            "matched": {"secret"},
            "token_count": 4,
            "body_chars": 25,
            "phrase_level": 3,
        }

    hits = searcher._fuse(
        [candidate("95_Private/privacy-canary.md"), candidate("10_Notes/note-0.md")],
        [],
        allowed=lambda note: True,  # the scope said yes to everything
        query=Query(text="persona secret", limit=8),
        note_bodies={},
    )
    assert [hit.note for hit in hits] == ["10_Notes/note-0.md"]
