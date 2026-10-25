"""Read-path resilience contracts for corrupt embeddings rows.

Round 7 taught the loader to refuse rows that do not fit the uniform matrix
(a self-consistent foreign-dim row, a foreign-fingerprint row). One corrupt
shape still slipped through: a *torn* blob — bytes whose length is not a
multiple of the float32 element size — raises inside ``np.frombuffer``
before the size check runs, and the uncaught ValueError killed every hybrid
search until a rebuild. These tests pin the contract: a row the loader
cannot parse is dropped like any other refusal, the search still answers,
and the round-7 size guard keeps its exact behavior. A sibling threat from
the same hand-edit model: the embeddings table has no STRICT constraint
(schema.py), so SQLite's dynamic typing lets a TEXT value sit in the
BLOB-affinity column — np.frombuffer raises TypeError for that, and the
refusal must behave the same way.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from secondbrain_mcp.index.embed import ModelInfo
from secondbrain_mcp.index.indexer import index_vault
from secondbrain_mcp.index.schema import initialize
from secondbrain_mcp.index.searcher import Query, Searcher


class _StubEmbedder:
    """Same deterministic dim-8 embedder the hot-path contracts use."""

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


def _make_vault(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    (vault / "00_Inbox").mkdir(parents=True)
    (vault / "00_Inbox" / "alpha.md").write_text(
        "# 阿尔法\n\nalpha beta gamma\n", encoding="utf-8"
    )
    return vault


def _overwrite_vector(
    db: Path, fingerprint: str, dim: int, blob: bytes | str
) -> str:
    """Hand-write one active chunk's embedding row with a raw blob (or a
    hand-edited non-blob value, stored as TEXT under BLOB affinity) and
    return its id.

    The write path only produces parseable blobs, so a torn row is built the
    way it arrives in production: something other than the indexer wrote it
    (a crash mid-write leaving a truncated page, a hand edit).
    """
    connection = initialize(db)
    try:
        chunk_id = connection.execute(
            "SELECT id FROM chunks WHERE active = 1 LIMIT 1"
        ).fetchone()["id"]
        connection.execute(
            "INSERT OR REPLACE INTO embeddings(chunk_id, fingerprint, dim, vector)"
            " VALUES(?, ?, ?, ?)",
            (chunk_id, fingerprint, dim, blob),
        )
        connection.commit()
        return chunk_id
    finally:
        connection.close()


def test_hybrid_search_survives_a_torn_vector_blob(tmp_path: Path) -> None:
    """A blob whose byte length is not a multiple of the float32 element
    size must be dropped like any other unusable row — not raise out of
    np.frombuffer and kill every hybrid search until a rebuild."""
    vault = _make_vault(tmp_path)
    db = tmp_path / "index.db"
    stub = _StubEmbedder(dim=8)
    index_vault(vault, db, embedder=stub)

    torn = _overwrite_vector(db, stub.info.fingerprint, 8, b"\x01\x02\x03")

    searcher = Searcher(db, embedder=stub)
    hits, diagnostics = searcher.search(Query(text="alpha", mode="hybrid"))
    # Lexical channel unaffected: the note is still found.
    assert "00_Inbox/alpha.md" in [hit.note for hit in hits]
    # The torn row is refused, and the refusal is visible (count >= 1).
    assert diagnostics.vectors_dropped == ("dim_mismatch:dropped=1",)
    assert torn not in searcher._cache["ids"]


def test_hybrid_search_survives_a_text_vector_value(tmp_path: Path) -> None:
    """A hand edit can leave a TEXT value in the BLOB-affinity vector
    column (embeddings has no STRICT table, so SQLite's dynamic typing
    accepts it); np.frombuffer then raises TypeError, not ValueError. The
    row must be dropped like any other unusable row — not raise out of
    _load_vectors and kill every hybrid search until a rebuild."""
    vault = _make_vault(tmp_path)
    db = tmp_path / "index.db"
    stub = _StubEmbedder(dim=8)
    index_vault(vault, db, embedder=stub)

    # Fingerprint and dim stay declared-consistent so the parse itself is
    # the only check this row fails.
    texted = _overwrite_vector(db, stub.info.fingerprint, 8, "not-a-blob")

    searcher = Searcher(db, embedder=stub)
    hits, diagnostics = searcher.search(Query(text="alpha", mode="hybrid"))
    # Lexical channel unaffected: the note is still found.
    assert "00_Inbox/alpha.md" in [hit.note for hit in hits]
    # The TEXT row is refused, and the refusal is visible (count >= 1).
    assert diagnostics.vectors_dropped == ("dim_mismatch:dropped=1",)
    assert texted not in searcher._cache["ids"]


def test_self_inconsistent_blob_is_still_dropped_as_dim_mismatch(
    tmp_path: Path,
) -> None:
    """Round-7 guard unchanged: a blob that parses (a multiple of 4 bytes)
    but does not agree with its own dim column is still refused under
    dim_mismatch."""
    vault = _make_vault(tmp_path)
    db = tmp_path / "index.db"
    stub = _StubEmbedder(dim=8)
    index_vault(vault, db, embedder=stub)

    _overwrite_vector(
        db, stub.info.fingerprint, 8, np.full(3, 1.0, dtype=np.float32).tobytes()
    )

    searcher = Searcher(db, embedder=stub)
    hits, diagnostics = searcher.search(Query(text="alpha", mode="hybrid"))
    assert "00_Inbox/alpha.md" in [hit.note for hit in hits]
    assert diagnostics.vectors_dropped == ("dim_mismatch:dropped=1",)
