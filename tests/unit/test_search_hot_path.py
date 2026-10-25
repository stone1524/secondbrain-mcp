"""Hot-path performance contracts for the lexical search.

Each test pins a property the shipped implementation is responsible for, and
that a plausible "optimization" could quietly break:

* the covering index on ``postings`` actually covers the phase-1 fetch (a
  query plan, not a latency number, so the test is machine-independent);
* the memoized identity keys are byte-identical to the expressions they
  replace — the phrase rescue keys on them, so a divergent stem silently
  changes which note a title query names;
* the memos are keyed by index state, so a rebuild can never serve stale keys;
* the scope walk is still applied to every candidate (memoizing keys must not
  become memoizing verdicts, and the private zone stays unreachable).
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import numpy as np

from secondbrain_mcp.index.embed import LexicalOnlyEmbedder, ModelInfo
from secondbrain_mcp.index.indexer import index_vault
from secondbrain_mcp.index.schema import initialize
from secondbrain_mcp.index.searcher import (
    Query,
    Searcher,
    phrase_key,
    stem_of,
)

VARIED_STEMS = (
    "a/b.md",
    "a/b.c.md",
    "a/.bashrc",
    "a/.md",
    "a/b",
    "a/b.",
    "dir/x",
    ".hidden.md",
    "a.b/c",
    "a/b.tar.gz",
    "weird/（1）.md",
    "a/b..md",
    "a/...md",
    "a/x .md",
    "a/..",
    "a/.",
    "a/",
    "a//b.md",
    "b.md",
    ".md",
    "..md",
    "a/b.md.",
    "00_Inbox/Conversations/2026-09-19-planning.md",
)


def _write_note(vault: Path, rel: str, content: str) -> Path:
    target = vault / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def test_stem_of_matches_pathlib_on_every_path_shape() -> None:
    mismatches = [
        (path, stem_of(path), PurePosixPath(path).stem)
        for path in VARIED_STEMS
        if stem_of(path) != PurePosixPath(path).stem
    ]
    assert mismatches == [], mismatches


def test_postings_have_a_covering_index_for_the_phase1_fetch(tmp_path: Path) -> None:
    """Phase 1 reads (chunk_id, term, tf) by term on every query. With only
    ``idx_postings_term`` indexed, every matching row needed a table b-tree
    lookup for the other two columns; the composite index answers the fetch
    from the index alone. Asserted as a query plan so the contract holds
    regardless of machine speed.

    The index is built by the *rebuild* (the write path), not by
    ``initialize()``: that function runs on every query, so a CREATE there is
    a table scan plus a b-tree write inside a read, and it fails with
    ``database is locked`` whenever a rebuild holds the writer.
    ``test_initialize_does_not_build_the_covering_index`` pins that half.
    """
    vault = tmp_path / "vault"
    _write_note(vault, "00_Inbox/alpha.md", "# 阿尔法\n\nalpha beta gamma\n")
    db = tmp_path / "index.db"
    index_vault(vault, db, embedder=LexicalOnlyEmbedder())

    connection = initialize(db)
    try:
        indexes = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
                " AND tbl_name = 'postings'"
            ).fetchall()
        }
        assert "idx_postings_term_chunk" in indexes, indexes
        plan = [
            str(row[-1])
            for row in connection.execute(
                "EXPLAIN QUERY PLAN SELECT chunk_id, term, tf FROM postings"
                " WHERE term IN (?, ?)",
                ("alpha", "beta"),
            ).fetchall()
        ]
        indexed = [line for line in plan if "postings" in line and "SEARCH" in line]
        assert indexed, plan
        assert any("COVERING INDEX" in line for line in indexed), plan
    finally:
        connection.close()


def test_initialize_does_not_build_the_covering_index(tmp_path: Path) -> None:
    """A read must not be a write. ``initialize()`` is the first statement of
    ``Searcher.search`` and of ``status()``; if it created
    ``idx_postings_term_chunk`` itself, a database built before that index
    existed would make the *next query* scan postings and write a b-tree —
    which blocks on the SQLite writer behind a concurrent rebuild for the full
    busy_timeout and then raises ``OperationalError`` (not a ``GatewayError``,
    so the client sees only "Error executing tool").

    Simulated at the schema level: drop the index, then call initialize() the
    way a read does, and require the index to still be absent — while asserting
    that the same database still answers queries from the legacy index.
    """
    vault = tmp_path / "vault"
    _write_note(vault, "00_Inbox/alpha.md", "# 阿尔法\n\nalpha beta gamma\n")
    db = tmp_path / "index.db"
    index_vault(vault, db, embedder=LexicalOnlyEmbedder())

    connection = initialize(db)
    try:
        connection.executescript("DROP INDEX idx_postings_term_chunk;")
        connection.commit()
    finally:
        connection.close()

    connection = initialize(db)  # exactly what a read path does first
    try:
        indexes = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
                " AND tbl_name = 'postings'"
            ).fetchall()
        }
        assert "idx_postings_term_chunk" not in indexes, indexes
    finally:
        connection.close()

    # The legacy index still answers the phase-1 fetch correctly.
    hits, _ = Searcher(db, embedder=None).search(Query(text="alpha", mode="lexical"))
    assert [hit.note for hit in hits] == ["00_Inbox/alpha.md"]

    # And the write path installs it, so a rebuild is all it takes.
    index_vault(vault, db, embedder=LexicalOnlyEmbedder())
    connection = initialize(db)
    try:
        indexes = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
                " AND tbl_name = 'postings'"
            ).fetchall()
        }
        assert "idx_postings_term_chunk" in indexes, indexes
    finally:
        connection.close()


def test_memoized_struct_keys_equal_the_inline_expressions(tmp_path: Path) -> None:
    """The memo holds exactly ``phrase_key(title)`` / ``phrase_key(Path(note)
    .stem)`` / ``phrase_key(heading)`` for the strings the scoring loop passed
    inline, and the same dicts are reused by the next query."""
    vault = _make_vault(tmp_path)
    db = tmp_path / "index.db"
    index_vault(vault, db, embedder=LexicalOnlyEmbedder())

    searcher = Searcher(db, embedder=None)
    hits, _ = searcher.search(Query(text="alpha", mode="lexical"))
    assert hits

    connection = initialize(db)
    try:
        generation = searcher._generation(connection)
        text_memo, stem_memo = searcher._struct_memos(connection, generation)
        # Both memos are populated by a real query, and every entry equals the
        # expression the loop used to run inline.
        assert stem_memo
        for note, value in stem_memo.items():
            assert value == phrase_key(PurePosixPath(note).stem), note
        assert text_memo
        for title, value in text_memo.items():
            assert value == phrase_key(title), title
    finally:
        connection.close()

    # A second query reuses the same two dicts (that reuse is the change).
    connection = initialize(db)
    try:
        before = searcher._struct_memos(connection, generation)
        searcher.search(Query(text="beta", mode="lexical"))
        after = searcher._struct_memos(connection, generation)
    finally:
        connection.close()
    assert after[0] is before[0]
    assert after[1] is before[1]


def test_memo_is_dropped_when_a_force_rebuild_restarts_the_generation(
    tmp_path: Path,
) -> None:
    """generation alone is not a safe key: ``initialize(force=True)`` drops the
    meta table and the counter restarts at 1, so a force rebuild lands on the
    *same* generation number with different rows. The memo keys on
    schema_version too — which every force rebuild bumps via DDL — so the old
    dict cannot be served."""
    vault = tmp_path / "vault"
    _write_note(vault, "00_Inbox/note.md", "# 初稿\n\nzeta eta\n")
    db = tmp_path / "index.db"
    index_vault(vault, db, embedder=LexicalOnlyEmbedder())

    searcher = Searcher(db, embedder=None)
    searcher.search(Query(text="zeta", mode="lexical"))
    connection = initialize(db)
    try:
        generation_before = searcher._generation(connection)
        first = searcher._struct_memos(connection, generation_before)
        assert first[1]
    finally:
        connection.close()

    (vault / "00_Inbox/note.md").write_text("# 改稿\n\ntheta iota\n", encoding="utf-8")
    index_vault(vault, db, embedder=LexicalOnlyEmbedder(), force=True)

    connection = initialize(db)
    try:
        generation_after = searcher._generation(connection)
        # The trap this change must survive: same generation, new index state.
        assert generation_after == generation_before
        refreshed = searcher._struct_memos(connection, generation_after)
    finally:
        connection.close()
    assert refreshed[0] is not first[0]
    assert refreshed[1] is not first[1]
    assert refreshed[0] == {} and refreshed[1] == {}


def test_memo_does_not_keep_a_retired_note_after_incremental_rebuild(
    tmp_path: Path,
) -> None:
    """After a rename the old path must not linger as a key whose stem gets
    served: an incremental rebuild bumps the generation, so the memo starts
    empty and refills from the live rows only."""
    vault = _make_vault(tmp_path)
    db = tmp_path / "index.db"
    index_vault(vault, db, embedder=LexicalOnlyEmbedder())

    searcher = Searcher(db, embedder=None)
    searcher.search(Query(text="kappa", mode="lexical"))
    connection = initialize(db)
    try:
        _, stem_memo = searcher._struct_memos(connection, searcher._generation(connection))
    finally:
        connection.close()
    assert "10_Notes/old-name.md" in stem_memo

    (vault / "10_Notes/old-name.md").unlink()
    _write_note(vault, "10_Notes/new-name.md", "# 卡帕\n\nalpha kappa\n")
    index_vault(vault, db, embedder=LexicalOnlyEmbedder())

    hits, _ = searcher.search(Query(text="kappa", mode="lexical"))
    assert [hit.note for hit in hits][:1] == ["10_Notes/new-name.md"]
    connection = initialize(db)
    try:
        _, refreshed = searcher._struct_memos(connection, searcher._generation(connection))
    finally:
        connection.close()
    assert "10_Notes/old-name.md" not in refreshed
    assert "10_Notes/new-name.md" in refreshed


def test_private_zone_is_still_unreachable_with_memoized_keys(tmp_path: Path) -> None:
    """The memo caches string *keys*, never scope verdicts. A private note
    sharing its title with a public one must stay invisible — the privacy
    scope must not be weakened by anything on the fast path."""
    vault = tmp_path / "vault"
    _write_note(vault, "00_Inbox/public.md", "# 共享标题\n\nomega psi\n")
    _write_note(vault, "95_Private/public.md", "# 共享标题\n\nomega psi\n")
    db = tmp_path / "index.db"
    index_vault(vault, db, embedder=LexicalOnlyEmbedder())

    hits, _ = Searcher(db, embedder=None).search(Query(text="omega", mode="lexical"))
    assert [hit.note for hit in hits] == ["00_Inbox/public.md"]
    # And the rescue still works: asking for the title names the public note.
    title_hits, _ = Searcher(db, embedder=None).search(
        Query(text="共享标题", mode="lexical")
    )
    assert [hit.note for hit in title_hits][:1] == ["00_Inbox/public.md"]




def _make_vault(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    _write_note(vault, "00_Inbox/alpha.md", "# 阿尔法\n\nalpha beta gamma\n")
    _write_note(vault, "10_Notes/old-name.md", "# 卡帕\n\nalpha kappa\n")
    _write_note(vault, "10_Notes/dotted.name.md", "# 点分\n\nalpha beta\n")
    _write_note(vault, "10_Notes/.hidden.md", "# 隐藏\n\nbeta lambda\n")
    return vault


class _StubEmbedder:
    """Deterministic dim-8 embeddings: same text, same unit vector.

    The slice of test_index.py's FakeEmbedder the vector-loader contracts
    need: an info block (whose fingerprint the index declares in meta and
    model_meta) plus encode_passages/encode_query. Keeps these tests offline
    like the rest of the file.
    """

    def __init__(self, dim: int = 8):
        self.info = ModelInfo(
            name="stub", dim=dim, revision="test", prefix_scheme="plain"
        )
        self._dim = dim

    def _vector(self, text: str) -> np.ndarray:
        seed = sum(ord(character) for character in text) % 997
        vector = np.random.default_rng(seed).random(self._dim).astype(np.float32)
        return vector / max(float(np.linalg.norm(vector)), 1e-9)

    def encode_passages(self, texts):
        return np.vstack([self._vector(text) for text in texts])

    def encode_query(self, text: str) -> np.ndarray:
        return self._vector(text)


def _inject_embedding(
    db: Path, fingerprint: str, dim: int, value: float
) -> str:
    """Replace one active chunk's embedding row by hand and return its id.

    The write path can only produce self-consistent rows, so the mixed
    libraries under test here are built the way they arrive in production:
    something other than the indexer wrote the row (a rebuild that crashed
    under the lock-stale race, a hand edit).
    """
    connection = initialize(db)
    try:
        chunk_id = connection.execute(
            "SELECT id FROM chunks WHERE active = 1 LIMIT 1"
        ).fetchone()["id"]
        connection.execute(
            "INSERT OR REPLACE INTO embeddings(chunk_id, fingerprint, dim, vector)"
            " VALUES(?, ?, ?, ?)",
            (chunk_id, fingerprint, dim, np.full(dim, value, dtype=np.float32).tobytes()),
        )
        connection.commit()
        return chunk_id
    finally:
        connection.close()


def test_hybrid_search_survives_a_dim_mismatched_vector_row(tmp_path: Path) -> None:
    """A mixed-dim embeddings library must degrade, not kill every search.

    The old loader checked only that each row agreed with *itself*
    (vector.size == dim) and handed whatever survived to np.vstack — so one
    self-consistent 16-dim row in an 8-dim library raised an uncaught
    ValueError there, and every search died until a rebuild. The contract: a
    row that does not fit the uniform matrix is refused at load (the write
    path's verdict, extended to the read), the search still answers
    lexically, and the diagnostics say what was dropped.
    """
    vault = _make_vault(tmp_path)
    db = tmp_path / "index.db"
    stub = _StubEmbedder(dim=8)
    index_vault(vault, db, embedder=stub)

    # Self-consistent 16-dim blob carrying the index's own fingerprint: the
    # per-row check passes it, so only the uniform-dim check can refuse it.
    _inject_embedding(db, stub.info.fingerprint, 16, 1.0)

    searcher = Searcher(db, embedder=stub)
    hits, diagnostics = searcher.search(Query(text="alpha", mode="hybrid"))
    assert "00_Inbox/alpha.md" in [hit.note for hit in hits]
    assert diagnostics.vectors_dropped == ("dim_mismatch:dropped=1",)
    assert diagnostics.as_dict()["vectors_dropped"] == ["dim_mismatch:dropped=1"]


def test_hybrid_search_excludes_a_fingerprint_mismatched_vector_row(
    tmp_path: Path,
) -> None:
    """schema.py promises a fingerprint mismatch is "refused rather than
    silently averaged" — that promise must hold on the read path too, not only
    in the indexer's _reconcile_model. A row embedded by another model (same
    dim, so the matrix could absorb it without complaint) must not enter the
    vector cache the semantic channel ranks against, and the refusal must be
    visible in the diagnostics.
    """
    vault = _make_vault(tmp_path)
    db = tmp_path / "index.db"
    stub = _StubEmbedder(dim=8)
    index_vault(vault, db, embedder=stub)

    impostor = ModelInfo(
        name="impostor", dim=8, revision="test", prefix_scheme="plain"
    )
    chunk_id = _inject_embedding(db, impostor.fingerprint, 8, 1.0)

    searcher = Searcher(db, embedder=stub)
    hits, diagnostics = searcher.search(Query(text="alpha", mode="hybrid"))
    assert chunk_id not in searcher._cache["ids"]
    assert diagnostics.vectors_dropped == ("fingerprint_mismatch:dropped=1",)
    assert "00_Inbox/alpha.md" in [hit.note for hit in hits]
