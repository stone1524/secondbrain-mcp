"""Hot-path call-count and exactness contracts for the searcher's scope walk,
body key, and chunk->path map.

Each test pins a property the round-9 hot-path work is responsible for, and
that a plausible "optimization" could quietly break:

* one scope verdict costs exactly one zone_of walk — the default-scope branch
  re-derived the same verdict through policy.in_default_scope, doubling the
  walk on the hottest line of the lexical loop;
* the body key is memoized per matched chunk with the same index-state
  discipline as the title/stem memos, so a repeated query makes zero new
  phrase_key calls for notes already seen, and a rebuild invalidates them;
* the memoized key is byte-identical to the inline expression it replaces —
  including the [:8000] cut on the joined bodies — and the phrase_level=2
  body-rescue verdict does not move;
* the chunk->path map rides the vector cache instead of being rebuilt from
  two parallel lists on every hybrid query.

The zone_of counter patches both bindings (this module's imported name and
core.policy's own global) because in_default_scope resolves zone_of through
policy's module globals at call time — the same discipline the round-9 probe
used to count 2 walks per verdict before the fix.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import secondbrain_mcp.core.policy as policy_mod
import secondbrain_mcp.index.searcher as searcher_mod
from secondbrain_mcp.index.embed import LexicalOnlyEmbedder, ModelInfo
from secondbrain_mcp.index.indexer import index_vault
from secondbrain_mcp.index.schema import initialize
from secondbrain_mcp.index.searcher import Query, Searcher, phrase_key


def _write_note(vault: Path, rel: str, content: str) -> Path:
    target = vault / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def _make_vault(tmp_path: Path) -> Path:
    """Three STANDARD notes whose bodies all mention "alpha", so one query
    produces several verdicts and several body-key candidates."""
    vault = tmp_path / "vault"
    _write_note(vault, "00_Inbox/alpha.md", "# 阿尔法\n\nalpha beta gamma\n")
    _write_note(vault, "10_Notes/alpha-notes.md", "# 阿尔法手记\n\nalpha kappa\n")
    _write_note(vault, "20_Areas/deep.md", "# 深度记录\n\nalpha lambda\n")
    return vault


def _count_zone_of(monkeypatch) -> dict[str, int]:
    counts = {"zone_of": 0}
    original = policy_mod.zone_of

    def counted(rel):
        counts["zone_of"] += 1
        return original(rel)

    monkeypatch.setattr(policy_mod, "zone_of", counted)
    monkeypatch.setattr(searcher_mod, "zone_of", counted)
    return counts


def _count_phrase_key(monkeypatch) -> dict[str, int]:
    counts = {"phrase_key": 0}
    original = searcher_mod.phrase_key

    def counted(value):
        counts["phrase_key"] += 1
        return original(value)

    monkeypatch.setattr(searcher_mod, "phrase_key", counted)
    return counts


def test_one_zone_of_walk_per_standard_scope_verdict(tmp_path, monkeypatch) -> None:
    """A single verdict on a STANDARD note walks the zone rules exactly once.

    The closure computed ``zone = zone_of(note)`` and then handed the same
    note to ``in_default_scope``, which re-ran ``zone_of`` inside policy —
    two full walks per verdict on the hottest line of the lexical loop. The
    counts include policy's own binding so a fix that merely renamed the
    call cannot slip through.
    """
    vault = _make_vault(tmp_path)
    db = tmp_path / "index.db"
    index_vault(vault, db, embedder=LexicalOnlyEmbedder())

    searcher = Searcher(db, embedder=None)
    allowed = searcher._scope(Query(text="alpha", mode="lexical"))

    counts = _count_zone_of(monkeypatch)
    verdict = allowed("00_Inbox/alpha.md")
    assert verdict is True
    assert counts["zone_of"] == 1, counts


def test_repeat_query_makes_no_new_body_or_struct_key_calls(
    tmp_path, monkeypatch
) -> None:
    """The second identical query on the same Searcher spends no phrase_key
    call on any note: body keys ride the per-chunk memo (same index-state key
    as the title/stem memos), so the only call left is the query's own
    full_key. Before the memo, every candidate note's joined bodies were
    re-keyed on every query."""
    vault = _make_vault(tmp_path)
    db = tmp_path / "index.db"
    index_vault(vault, db, embedder=LexicalOnlyEmbedder())

    searcher = Searcher(db, embedder=None)
    searcher.search(Query(text="alpha", mode="lexical"))  # fills every memo

    counts = _count_phrase_key(monkeypatch)
    hits, _diagnostics = searcher.search(Query(text="alpha", mode="lexical"))
    assert hits, "the repeat query must still answer"
    # The one remaining call is full_key = phrase_key(query text): a property
    # of the query, not of any note.
    assert counts["phrase_key"] == 1, counts
    # And the body memo did not grow while serving it.
    body_memo_size = len(searcher._struct_cache["body"])
    searcher.search(Query(text="alpha", mode="lexical"))
    assert len(searcher._struct_cache["body"]) == body_memo_size
    assert body_memo_size > 0, "the memo must actually be filled by the first pass"


def test_body_keys_refill_after_a_force_rebuild(tmp_path, monkeypatch) -> None:
    """The memo is keyed by index state like the title/stem memos: a force
    rebuild bumps schema_version via DDL (the generation counter restarts at
    the same value), so the next query must refill from the live rows instead
    of serving the previous index's keys."""
    vault = _make_vault(tmp_path)
    db = tmp_path / "index.db"
    index_vault(vault, db, embedder=LexicalOnlyEmbedder())

    searcher = Searcher(db, embedder=None)
    counts = _count_phrase_key(monkeypatch)

    before = counts["phrase_key"]
    searcher.search(Query(text="alpha", mode="lexical"))
    cold_calls = counts["phrase_key"] - before
    assert cold_calls > 1, "a cold pass must fill the memos"

    index_vault(vault, db, embedder=LexicalOnlyEmbedder(), force=True)

    before = counts["phrase_key"]
    searcher.search(Query(text="alpha", mode="lexical"))
    rebuilt_calls = counts["phrase_key"] - before
    assert rebuilt_calls == cold_calls, (cold_calls, rebuilt_calls)


def test_body_key_helper_matches_the_inline_expression_byte_for_byte() -> None:
    """The reassembled joined key equals ``phrase_key(" ".join(bodies)[:8000])``
    exactly — phrase_key deletes non-alphanumeric characters, so it
    distributes over a join whose separator carries none, and the [:8000] cut
    lands inside at most one chunk (whose prefix is keyed fresh). A second
    call with the same chunks makes zero phrase_key calls."""
    helper = searcher_mod._struct_body_key
    cases = [
        ["alpha beta gamma"],
        ["alpha", "beta gamma", "delta"],
        ["检查点，引擎。", "cache-check", "重试机制"],
        # The [:8000] cut lands mid-chunk / on a separator / at the boundary.
        ["x" * 3000, "y" * 6000],
        ["x" * 7999, "tail"],
        ["x" * 8000, "tail"],
        ["x" * 7999, "y", "z"],
        ["", "alpha", ""],
        # The join space shields the Greek final-sigma rule, so per-part
        # lowercasing matches whole-string lowercasing even here.
        ["ΟΔΟΣ", "ΣΑΡΞ"],
        [],
    ]
    for bodies in cases:
        chunk_ids = [f"chunk-{index}" for index in range(len(bodies))]
        memo: dict[str, str] = {}
        assert helper(memo, chunk_ids, bodies) == phrase_key(
            " ".join(bodies)[:8000]
        ), bodies
    # Steady state: every chunk key memoized, zero fresh calls.
    bodies = cases[1]
    chunk_ids = [f"chunk-{index}" for index in range(len(bodies))]
    memo: dict[str, str] = {}
    helper(memo, chunk_ids, bodies)
    counts = {"phrase_key": 0}
    original = searcher_mod.phrase_key

    def counted(value):
        counts["phrase_key"] += 1
        return original(value)

    searcher_mod.phrase_key = counted
    try:
        helper(memo, chunk_ids, bodies)
    finally:
        searcher_mod.phrase_key = original
    assert counts["phrase_key"] == 0, counts


def test_phrase_level_two_rescue_verdict_survives_memoization(tmp_path) -> None:
    """A query named nowhere in the title/stem/heading but present in the body
    must still earn phrase_level 2 — cold (keys computed) and warm (keys
    served from the memo). This is the ranking-regression anchor for the
    body-key memo: the verdict comes out of the memoized value."""
    vault = tmp_path / "vault"
    _write_note(
        vault,
        "20_Areas/深空日志.md",
        "# 深空日志\n\n远处星系记录了量子涨落的信号。\n",
    )
    _write_note(vault, "20_Areas/其他.md", "# 其他\n\n无关内容。\n")
    db = tmp_path / "index.db"
    index_vault(vault, db, embedder=LexicalOnlyEmbedder())

    searcher = Searcher(db, embedder=None)
    query = "量子涨落"

    def phrase_levels() -> dict[str, int]:
        connection = initialize(db)
        try:
            generation = searcher._generation(connection)
            tokens = searcher._tokenize(query)
            scope = searcher._scope(Query(text=query, mode="lexical"))
            note_bodies = searcher._note_bodies(connection, generation)
            ranked = searcher._lexical(
                connection,
                query,
                tokens,
                scope,
                note_bodies=note_bodies,
                generation=generation,
            )
            return {entry["note"]: entry["phrase_level"] for entry in ranked}
        finally:
            connection.close()

    cold = phrase_levels()
    assert cold["20_Areas/深空日志.md"] == 2, cold
    warm = phrase_levels()  # same Searcher: every body key now comes from the memo
    assert warm == cold, (cold, warm)


class _StubEmbedder:
    """Deterministic dim-8 embeddings: same text, same unit vector (the slice
    of the contracts the vector loader needs, kept offline)."""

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


def test_paths_by_chunk_rides_the_vector_cache(tmp_path) -> None:
    """The chunk->path map is a property of the loaded vector cache, built
    once per index state next to the ids and paths it zips — not re-zipped
    from those two lists on every hybrid query."""
    vault = _make_vault(tmp_path)
    db = tmp_path / "index.db"
    stub = _StubEmbedder(dim=8)
    index_vault(vault, db, embedder=stub)

    searcher = Searcher(db, embedder=stub)
    hits, _diagnostics = searcher.search(Query(text="alpha", mode="hybrid"))
    assert hits
    assert searcher._cache["paths_by_chunk"] == dict(
        zip(searcher._cache["ids"], searcher._cache["paths"], strict=True)
    )


def test_searcher_and_registry_minimize_sqlite_connections_per_query(
    tmp_path, monkeypatch
) -> None:
    """A healthy search must not open 4-5 SQLite connections per call.
    Searcher.search() directly opens 1 connection; registry dispatch("search")
    with include_archive=True on an already-indexed archive opens at most 2
    (1 registry health probe + 1 searcher query connection)."""
    import sqlite3

    from secondbrain_mcp.adapters.mcp_stdio import build_registry, dispatch
    from secondbrain_mcp.core.config import Settings

    vault = _make_vault(tmp_path)
    _write_note(vault, "98_Archive/old.md", "# 归档\n\nalpha archived note\n")
    state = tmp_path / "state"
    settings = Settings(
        vault_root=vault.resolve(),
        state_root=state,
        agent_label="perf",
        rag_db=state / "index.db",
        audit_log=state / "logs" / "audit.jsonl",
        lock_dir=state / "locks",
        semantic_enabled=False,
    )
    registry, _ = build_registry(settings)
    dispatch("index_rebuild", {}, registry)
    # Prime archive index once
    dispatch("search", {"query": "alpha", "include_archive": True}, registry)

    connect_calls = {"count": 0}
    real_connect = sqlite3.connect

    def counting_connect(*args, **kwargs):
        connect_calls["count"] += 1
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", counting_connect)

    # Direct Searcher.search: exactly 1 connection
    searcher = Searcher(settings.rag_db, embedder=None)
    hits, _ = searcher.search(Query(text="alpha", mode="lexical"))
    assert hits
    assert connect_calls["count"] == 1, (
        f"Searcher.search should open 1 connection, opened {connect_calls['count']}"
    )

    # Full tool dispatch with include_archive=True: at most 2 connections
    connect_calls["count"] = 0
    payload = dispatch("search", {"query": "alpha", "include_archive": True}, registry)
    assert payload["hits"]
    assert connect_calls["count"] <= 2, (
        f"dispatch('search') should open <=2 connections, opened {connect_calls['count']}"
    )

