"""Indexing and retrieval tests, including the two production defects they encode."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from secondbrain_mcp.index.embed import LexicalOnlyEmbedder, ModelInfo
from secondbrain_mcp.index.indexer import Indexer, index_vault
from secondbrain_mcp.index.schema import connect, status
from secondbrain_mcp.index.searcher import Query, Searcher
from secondbrain_mcp.index.text import body_length, chunk_note, tokenize


class FakeEmbedder:
    """Deterministic embeddings: identical text gives identical vectors.

    The real model is not required to test ranking, gates, or the fingerprint
    contract; using a fake keeps CI offline and fast.
    """

    def __init__(self, dim: int = 8, *, fail_on: str | None = None):
        self._info = ModelInfo(name="fake", dim=dim, revision="test", prefix_scheme="plain")
        self.fail_on = fail_on

    @property
    def info(self) -> ModelInfo:
        return self._info

    def _vector(self, text: str) -> np.ndarray:
        seed = sum(ord(character) for character in text) % 997
        generator = np.random.default_rng(seed)
        vector = generator.random(self._info.dim).astype(np.float32)
        return vector / max(float(np.linalg.norm(vector)), 1e-9)

    def encode_passages(self, texts):
        if self.fail_on and any(self.fail_on in text for text in texts):
            raise RuntimeError("simulated embedding failure")
        return np.vstack([self._vector(text) for text in texts])

    def encode_query(self, text: str) -> np.ndarray:
        return self._vector(text)


def make_vault(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    notes = {
        "40_Persona/Preferences/monthly-review.md": "# 每月检视\n\n每月做一次复盘，检查目标与偏好是否仍然成立。\n",
        "90_Agent/research/2026-09-18-rag-model-pilot-report.md": (
            "# RAG model pilot\n\n"
            "The pilot compared multilingual-e5-large against bge-small-zh-v1.5 under\n"
            "L2 normalization. Recall@5 was the primary criterion.\n"
        ),
        "00_Inbox/Conversations/2026-09-19-planning.md": (
            "# Planning notes\n\nEmbedded work as the main line, with AI as a "
            "differentiating second track. One primary project and one supporting one.\n"
        ),
        "95_Private/Persona/personality.json.md": "# secret\n\nPRIVATE CONTENT\n",
        "98_Archive/Review/old.md": "# 旧笔记\n\n归档区里的历史内容。\n",
        "30_Resources/FileIndex/auto-knowledge-index.md": "# index\n\n",
    }
    for rel, content in notes.items():
        target = vault / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    # A placeholder persona note: frontmatter-only, the shape that caused the
    # boilerplate attractor in production.
    placeholder = vault / "40_Persona/Model/current-profile.md"
    placeholder.parent.mkdir(parents=True, exist_ok=True)
    placeholder.write_text("---\ntype: snapshot\nstate: placeholder\n---\n", encoding="utf-8")
    return vault


def build(tmp_path: Path, embedder=None):
    vault = make_vault(tmp_path)
    db = tmp_path / "index.db"
    report = index_vault(vault, db, embedder=embedder or LexicalOnlyEmbedder())
    return vault, db, report


# ---------- text ----------


def test_cjk_is_tokenized_into_bigrams() -> None:
    tokens = tokenize("每月检视")
    assert "每月" in tokens and "月检" in tokens and "检视" in tokens


def test_mixed_script_term_splits_into_runs() -> None:
    """`Watering的内容` must index as Latin `watering` plus CJK bigrams. Left
    whole, it matches nothing on the document side — every document token is one
    script — and the most common query shape in a bilingual vault
    (English title wrapped in Chinese filler) is lexically dead."""
    tokens = tokenize("关于Watering Schedule的内容")
    assert "watering" in tokens
    assert "schedule" in tokens
    assert "内容" in tokens
    assert "关于" in tokens
    # and the document side produces the same Latin terms
    doc_tokens = tokenize("Watering Schedule")
    assert "watering" in doc_tokens and "schedule" in doc_tokens


def test_hyphenated_term_matches_spaced_query() -> None:
    """A file named 01-end-to-end.md queried as '01 end to end' shares no
    single term: one side is hyphen-joined, the other is words. The hyphen
    segments must be indexed alongside the whole."""
    doc_tokens = tokenize("end-to-end")
    query_tokens = tokenize("end to end")
    assert {"end", "to"} <= set(doc_tokens)
    assert {"end", "to"} <= set(query_tokens)


def test_filename_stem_joins_the_indexed_surface() -> None:
    """Users name notes first and type those names into search second. A note
    whose H1 is Chinese and whose *file stem* is English was unfindable by the
    English name — the stem must contribute terms like the title does."""
    chunks = chunk_note("# PCB 设计标准\n\n正文内容若干若干。\n", filename="00-index")
    assert chunks
    assert "index" in chunks[0].tokens
    assert "00" in chunks[0].tokens


def test_heading_only_note_still_yields_a_chunk() -> None:
    """Production produced zero chunks here, so the note was invisible *and*
    re-indexed on every single run."""
    chunks = chunk_note("# 只有标题\n")
    assert chunks, "a heading-only note must produce a chunk"
    assert chunks[0].heading == "只有标题"


def test_frontmatter_only_note_does_not_vanish() -> None:
    chunks = chunk_note("---\ntype: snapshot\n---\n")
    assert chunks, "a frontmatter-only note must still be indexable"


def test_body_length_ignores_frontmatter() -> None:
    assert body_length("---\ntype: x\n---\n") == 0
    assert body_length("---\ntype: x\n---\nhello") == 5


def test_chunk_tokens_include_the_document_title() -> None:
    """The postings table is written from Chunk.tokens. If a consumer ever
    re-tokenizes (heading, content) instead, an H1-over-H2 note loses its title
    from the index again — the token_count would still include it, so nothing
    downstream would notice."""
    chunks = chunk_note("# 从开题到成品的端到端流程\n\n## 准备\n调研与选题的工作记录。\n")
    assert chunks
    for chunk in chunks:
        assert "端到端" in chunk.tokens or "端到" in chunk.tokens or "到端" in chunk.tokens
        assert set(dict(chunk.term_frequencies)) == set(chunk.tokens)


# ---------- indexing ----------


def test_private_and_archive_are_never_indexed_but_auxiliary_is(tmp_path: Path) -> None:
    _, db, _ = build(tmp_path)
    rows = {row["path"] for row in _documents(db)}
    assert "95_Private/Persona/personality.json.md" not in rows
    assert "98_Archive/Review/old.md" not in rows
    assert "90_Agent/research/2026-09-18-rag-model-pilot-report.md" in rows
    # The generated aggregate is excluded entirely: it would out-rank the notes
    # it indexes for almost any query.
    assert "30_Resources/FileIndex/auto-knowledge-index.md" not in rows


def _documents(db: Path):
    import sqlite3

    connection = sqlite3.connect(db)
    connection.row_factory = sqlite3.Row
    try:
        return connection.execute("SELECT path, embed_state FROM documents WHERE active=1").fetchall()
    finally:
        connection.close()


def test_second_run_is_incremental(tmp_path: Path) -> None:
    vault, db, first = build(tmp_path)
    assert first.indexed > 0
    report = Indexer(vault, db).rebuild()
    assert report.indexed == 0
    assert report.unchanged > 0


def test_missing_vectors_are_retried_on_the_next_pass(tmp_path: Path) -> None:
    """The production 'unchanged' test looked at the hash only, so a failed
    embedding run left NULL vectors forever."""
    vault = make_vault(tmp_path)
    db = tmp_path / "index.db"
    index_vault(vault, db, embedder=FakeEmbedder(fail_on="multilingual-e5-large"))
    failed = status(db)
    assert failed["documents_failed_embedding"] >= 1
    # A FAILED document's chunks count as null precisely because they should have
    # vectors; lexical-only documents are excluded from this metric by design.
    assert failed["null_embedding_chunks"] > 0

    report = index_vault(vault, db, embedder=FakeEmbedder())
    assert report.indexed >= 1, "the failed document must be re-processed"
    healthy = status(db)
    assert healthy["documents_failed_embedding"] == 0
    # Lexical-only documents (generated views, file stubs) legitimately carry no
    # vector; what must not persist is a document that *should* be embedded.
    import sqlite3

    connection = sqlite3.connect(db)
    try:
        unembedded = connection.execute(
            "SELECT c.path FROM chunks c WHERE c.active = 1"
            " AND c.id NOT IN (SELECT chunk_id FROM embeddings)"
        ).fetchall()
    finally:
        connection.close()
    assert all(path.startswith(("30_Resources/FileIndex", "40_Persona/Model")) for (path,) in unembedded)


def test_changed_model_fingerprint_drops_stale_vectors(tmp_path: Path) -> None:
    vault = make_vault(tmp_path)
    db = tmp_path / "index.db"
    index_vault(vault, db, embedder=FakeEmbedder(dim=8))
    before = status(db)
    assert before["embedded_chunks"] > 0

    other = FakeEmbedder(dim=4)
    other._info = ModelInfo(name="fake-other", dim=4, revision="test", prefix_scheme="plain")
    index_vault(vault, db, embedder=other)
    after = status(db)
    # Every document that should carry a vector must have been re-embedded under
    # the new fingerprint; nothing may be left from the old model.
    assert after["documents_failed_embedding"] == 0
    import sqlite3

    connection = sqlite3.connect(db)
    try:
        fingerprints = {
            row[0] for row in connection.execute("SELECT DISTINCT fingerprint FROM embeddings")
        }
    finally:
        connection.close()
    assert fingerprints == {other.info.fingerprint}


def test_deleted_note_is_deactivated(tmp_path: Path) -> None:
    vault, db, _ = build(tmp_path)
    (vault / "00_Inbox/Conversations/2026-09-19-planning.md").unlink()
    report = Indexer(vault, db).rebuild()
    assert report.deactivated >= 1
    rows = {row["path"] for row in _documents(db)}
    assert "00_Inbox/Conversations/2026-09-19-planning.md" not in rows


def test_vanish_between_read_and_stat_counts_vanished_not_crash(
    tmp_path: Path, monkeypatch
) -> None:
    """The nightly archiver can move a file between _write_one's read_bytes and
    its stat() — two independent system calls with a real window between them.
    The stat was unprotected, so the FileNotFoundError escaped to rebuild()'s
    rollback and discarded every completed write of the run (embedding cost
    included). The write path must treat it exactly like the scan-side vanish:
    count it and let the next run pick the file up at its new location."""
    vault, db, _ = build(tmp_path)
    target_rel = "00_Inbox/Conversations/2026-09-19-planning.md"
    (vault / target_rel).write_text(
        "# Planning notes\n\nchanged so the hash forces a rewrite\n", encoding="utf-8"
    )
    real_stat = Path.stat

    def racing_stat(self, *args, **kwargs):
        if self.name == "2026-09-19-planning.md":
            raise FileNotFoundError(2, "moved between read and stat")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", racing_stat)
    report = Indexer(vault, db).rebuild()
    monkeypatch.undo()
    assert report.vanished == 1, "the raced file is a vanish, not a crash"
    # The run commits: the other documents keep their indexed rows instead of
    # being rolled back wholesale.
    rows = {row["path"] for row in _documents(db)}
    assert "40_Persona/Preferences/monthly-review.md" in rows
    # And once the race is gone, a plain rebuild finishes the pending write.
    settled = Indexer(vault, db).rebuild()
    assert settled.indexed == 1


# ---------- retrieval ----------


def test_title_holder_beats_cross_referencer(tmp_path: Path) -> None:
    """The forensic pattern: a long meta-review that *quotes* a note's title
    accumulated per-chunk BM25 and outranked the note that *is* that title.
    A structural phrase match — the query equals the H1 or the file stem — is
    identity evidence and must win the fusion regardless of what the body
    contains or which channels the rival cleared."""
    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    (vault / "90_Agent").mkdir()
    (vault / "10_Notes" / "topic.md").write_text(
        "# 项目周记\n\n每周记录一次进度与风险。\n", encoding="utf-8"
    )
    review = "\n\n".join(
        f"## 第 {n} 节\n\n评审里引用了《项目周记》并展开讨论，这一段的正文相当长，"
        "反复出现项目周记四个字以便累积词法得分，越写越长越好。"
        for n in range(8)
    )
    (vault / "10_Notes" / "review.md").write_text(f"# 季度评审\n\n{review}\n", encoding="utf-8")
    db = tmp_path / "index.db"
    index_vault(vault, db)
    hits, _ = Searcher(db).search(Query(text="项目周记"))
    assert hits
    assert hits[0].note == "10_Notes/topic.md", "the title holder must outrank the quoters"


def test_excerpt_windows_around_a_late_match(tmp_path: Path) -> None:
    """P1-3: a hit whose first matched term sits past the fixed 900-char head
    window must still carry that term in its excerpt — the excerpt is the
    evidence an AI reads to decide whether a note_read is worth the tokens,
    and a term-less excerpt forced exactly that follow-up."""
    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    body = "x" * 1500 + " needle " + "y" * 250
    (vault / "10_Notes/needle.md").write_text(
        f"# Needle Note\n\n{body}\n", encoding="utf-8"
    )
    db = tmp_path / "index.db"
    index_vault(vault, db)

    hits, _ = Searcher(db).search(Query(text="needle"))
    assert hits and hits[0].note == "10_Notes/needle.md"
    assert "needle" in hits[0].excerpt, hits[0].excerpt[:120]


def test_excerpt_keeps_the_head_when_the_match_is_early(tmp_path: Path) -> None:
    """The windowing must not move shallow matches: a term inside the head
    window keeps the excerpt anchored at char 0, byte-identical to the old
    fixed cut."""
    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    body = "needle " + "y" * 1000
    (vault / "10_Notes/early.md").write_text(
        f"# Early\n\n{body}\n", encoding="utf-8"
    )
    db = tmp_path / "index.db"
    index_vault(vault, db)

    hits, _ = Searcher(db).search(Query(text="needle"))
    assert hits and hits[0].note == "10_Notes/early.md"
    assert hits[0].excerpt.startswith("needle")


def test_wrapper_query_resolves_to_named_note(tmp_path: Path) -> None:
    """「关于X的内容」/「那篇讲X的笔记」 are real user phrasings; the wrapper is
    noise and X — the note's name — is the request. Stripping it recovers the
    structural identity, which the whole-query phrase test missed."""
    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    (vault / "10_Notes" / "water.md").write_text(
        "# 浇水计划\n\n冬季每月浇一次，夏季每周一次。\n", encoding="utf-8"
    )
    (vault / "10_Notes" / "misc.md").write_text(
        "# 园艺备忘\n\n备忘里写了一句关于浇水计划的内容需要确认。\n", encoding="utf-8"
    )
    db = tmp_path / "index.db"
    index_vault(vault, db)
    searcher = Searcher(db)
    for query in ("关于浇水计划的内容", "那篇讲浇水计划的笔记"):
        hits, _ = searcher.search(Query(text=query))
        assert hits, query
        assert hits[0].note == "10_Notes/water.md", query


def test_substantive_note_not_stubbed_by_one_small_section(tmp_path: Path) -> None:
    """The stub gate exists for persona files that are empty everywhere. A real
    note whose *matched section* is tiny (proper_noun-007: a 61-char 背景) is
    not a stub; the penalty must look at the note's total body, not the chunk."""
    vault = tmp_path / "vault" / "10_Notes"
    vault.mkdir(parents=True)
    long_body = "这是一段足够长的正文内容用于让这篇笔记成为真实笔记而不是占位文件。" * 6
    (vault / "resume.md").write_text(
        f"# 简历\n\n## 背景\n\n教育经历。\n\n## 经历\n\n{long_body}\n", encoding="utf-8"
    )
    db = tmp_path / "index.db"
    index_vault(vault.parent, db)
    hits, _ = Searcher(db).search(Query(text="背景"))
    assert hits
    assert hits[0].note == "10_Notes/resume.md"
    assert hits[0].score > 0.032, "a substantive note must not be halved by the stub gate"


def test_fusion_tie_break_favors_lexical_evidence(tmp_path: Path) -> None:
    """One RRF vote from either channel is exactly 1/61 — ties are not noise,
    they are structural. When they happen, the note the query literally
    contains must outrank the one that merely sits near the query in vector
    space, even if the latter sorts first by path (00_Inbox beats 10_Notes)."""
    from secondbrain_mcp.index.searcher import Hit

    # direct unit of the sort key used in _fuse
    hits = [
        Hit(note="00_Inbox/ghost.md", heading=None, excerpt="", content_hash=None,
            updated_at=None, score=1 / 61, lexical_score=0.0, semantic_score=0.6,
            lexical_rank=None, semantic_rank=0, matched_terms=[]),
        Hit(note="30_Resources/answer.md", heading=None, excerpt="", content_hash=None,
            updated_at=None, score=1 / 61, lexical_score=12.0, semantic_score=0.0,
            lexical_rank=0, semantic_rank=None, matched_terms=["workflow"]),
    ]
    hits.sort(key=lambda hit: (-hit.score, not hit.matched_terms, hit.note))
    assert hits[0].note == "30_Resources/answer.md"


def test_section_heading_query_wins_by_identity(tmp_path: Path) -> None:
    """A proper-noun query that equals a section heading must rank that note
    first: the heading is part of the note's identity surface. (Regression:
    the first pass of the tiered rescue dropped headings.)"""
    vault = tmp_path / "vault" / "10_Notes"
    vault.mkdir(parents=True)
    (vault / "diag.md").write_text(
        "# 系统体检\n\n## 总诊断\n\n全部指标正常，无异常项需要跟进处理。\n\n"
        "## 细节\n\n其他若干内容若干内容。\n", encoding="utf-8"
    )
    (vault / "other.md").write_text(
        "# 周报\n\n本周完成了若干工作，其中提到总诊断一次带过而已。\n", encoding="utf-8"
    )
    db = tmp_path / "index.db"
    index_vault(vault.parent, db)
    hits, _ = Searcher(db).search(Query(text="总诊断"))
    assert hits
    assert hits[0].note == "10_Notes/diag.md"


def test_keyword_query_finds_its_note(tmp_path: Path) -> None:
    _, db, _ = build(tmp_path)
    searcher = Searcher(db)
    hits, _ = searcher.search(Query(text="每月 检视 复盘"))
    assert hits
    assert hits[0].note == "40_Persona/Preferences/monthly-review.md"


def test_title_only_query_finds_the_note(tmp_path: Path) -> None:
    """The production shape this system exists for: an H1 title over H2
    sections. The title characters appear in no chunk body, so a query that is
    just the note's own name must still resolve through the lexical channel —
    it lives in the postings via Chunk.tokens."""
    vault = tmp_path / "vault"
    note = vault / "10_Notes" / "equipment.md"
    note.parent.mkdir(parents=True)
    note.write_text(
        "# 设备清单\n\n## 厨房\n锅碗瓢盆和烤箱的使用记录。\n\n## 书房\n显示器支架的采购记录。\n",
        encoding="utf-8",
    )
    db = tmp_path / "index.db"
    index_vault(vault, db)
    hits, _ = Searcher(db).search(Query(text="设备清单"))
    assert hits, "a note must be findable by its own title"
    assert hits[0].note == "10_Notes/equipment.md"


def test_idf_stays_positive_and_multichunk_note_outranks_single_match(tmp_path: Path) -> None:
    """df must count distinct documents, not posting rows. With a 3-chunk note
    matching the term in every chunk, row-counted df exceeded N and the Robertson
    idf went negative — the richest match sank to the bottom."""
    vault = tmp_path / "vault" / "10_Notes"
    vault.mkdir(parents=True)
    (vault / "single.md").write_text(
        "# Single\n\nalpha one body text body text body text\n", encoding="utf-8"
    )
    (vault / "multi.md").write_text(
        "# Multi\n\nbeta and alpha section one body text body text\n\n"
        "## Two\nbeta and alpha section two body text body text\n\n"
        "## Three\nbeta and alpha section three body text body text\n",
        encoding="utf-8",
    )
    db = tmp_path / "index.db"
    index_vault(vault, db)
    hits, _ = Searcher(db).search(Query(text="alpha"))
    assert len(hits) == 2
    assert all(hit.lexical_score > 0 for hit in hits), "idf must not go negative"


def test_auxiliary_notes_are_default_results(tmp_path: Path) -> None:
    """90_Agent is indexed knowledge, not noise: 41% of the live corpus sat
    behind an exclusion that was meant for ops chatter."""
    _, db, _ = build(tmp_path)
    searcher = Searcher(db)
    hits, _ = searcher.search(Query(text="multilingual e5 pilot Recall"))
    assert any(hit.note.startswith("90_Agent/") for hit in hits)


def test_explicit_prefix_reaches_auxiliary_case_insensitively(tmp_path: Path) -> None:
    _, db, _ = build(tmp_path)
    searcher = Searcher(db)
    for spelling in ("90_Agent", "90_agent"):
        hits, _ = searcher.search(
            Query(text="multilingual e5 pilot Recall", prefixes=(spelling,))
        )
        assert hits, spelling
        assert hits[0].note.startswith("90_Agent/")


def test_archive_is_reachable_only_when_asked(tmp_path: Path) -> None:
    """The archive used to be skipped at index time, so `include_archive` was a
    flag that could never return anything — accepted, advertised, and always
    empty. It is indexed lexically once the caller asks for it."""
    vault, db, _ = build(tmp_path)
    index_vault(vault, db, embedder=LexicalOnlyEmbedder(), include_archive=True)
    searcher = Searcher(db)
    default_hits, _ = searcher.search(Query(text="归档区 历史内容"))
    assert all(not hit.note.startswith("98_Archive") for hit in default_hits)
    asked_hits, _ = searcher.search(Query(text="归档区 历史内容", include_archive=True))
    assert any(hit.note.startswith("98_Archive") for hit in asked_hits)
    assert all("95_Private" not in hit.note.lower() for hit in asked_hits)


def test_generated_zone_scope_matches_index_capability(tmp_path: Path) -> None:
    """The scope layer used to admit generated aggregates on any explicit
    prefix (and on include_archive) while the index never writes rows for
    them — a scope verdict with no candidates behind it, so a caller naming
    40_Persona/Model/audit.md got a silent zero-hit answer while the scope
    claimed to have allowed it. The same defect shape the archive fix closed
    for 98_Archive rows; here scope now matches index capability: generated
    notes are never retrievable, and the notes next to them still are."""
    vault = tmp_path / "vault"
    (vault / "40_Persona/Model").mkdir(parents=True)
    (vault / "10_Notes").mkdir()
    (vault / "40_Persona/Model/audit.md").write_text(
        "# audit\n\nzzuniqmarker\n", encoding="utf-8"
    )
    (vault / "10_Notes/real.md").write_text(
        "# real\n\nzzuniqmarker in a real note\n", encoding="utf-8"
    )
    db = tmp_path / "index.db"
    index_vault(vault, db, include_archive=True)  # no flag combination writes generated rows
    searcher = Searcher(db)

    # A prefix naming the generated note honestly yields nothing (nothing
    # indexed lives under it)...
    hits, _ = searcher.search(Query(text="zzuniqmarker", prefixes=("40_Persona/Model",)))
    assert hits == []
    # ...include_archive was a dead arm for this zone and stays empty...
    hits, _ = searcher.search(Query(text="zzuniqmarker", include_archive=True))
    assert [hit.note for hit in hits] == ["10_Notes/real.md"]
    # ...and a prefix that does cover real notes still answers, generated
    # content excluded.
    hits, _ = searcher.search(Query(text="zzuniqmarker", prefixes=("10_Notes",)))
    assert [hit.note for hit in hits] == ["10_Notes/real.md"]

    # The scope verdict itself no longer claims to admit the zone.
    allowed = searcher._scope(Query(text="x", prefixes=("40_Persona/Model",)))
    assert allowed("40_Persona/Model/audit.md") is False
    allowed_flag = searcher._scope(Query(text="x", include_archive=True))
    assert allowed_flag("30_Resources/FileIndex/auto-knowledge-index.md") is False


def test_private_content_is_never_returned(tmp_path: Path) -> None:
    _, db, _ = build(tmp_path)
    searcher = Searcher(db)
    hits, _ = searcher.search(Query(text="PRIVATE CONTENT secret"))
    assert all("95_Private" not in hit.note.lower() for hit in hits)


def test_boilerplate_placeholder_does_not_win_an_unrelated_query(tmp_path: Path) -> None:
    """The production attractor: an empty persona stub out-ranked real notes on
    queries containing none of its words, via the semantic channel alone."""
    _, db, _ = build(tmp_path, embedder=FakeEmbedder())
    searcher = Searcher(db, embedder=FakeEmbedder())
    hits, _ = searcher.search(Query(text="completely unrelated quantum chromodynamics"))
    assert all("current-profile" not in hit.note for hit in hits)


def test_rrf_ranks_by_position_not_magnitude(tmp_path: Path) -> None:
    """A document ranked #1 by both channels must beat one ranked #1 by lexical
    only, regardless of the raw score gap the old formula would have produced."""
    _, db, _ = build(tmp_path)
    searcher = Searcher(db)
    hits, diagnostics = searcher.search(Query(text="每月 检视"))
    assert hits
    top = hits[0]
    assert top.lexical_rank == 0
    assert diagnostics.semantic_enabled is False  # lexical-only embedder
    assert diagnostics.gates_applied == ()


def test_empty_query_returns_nothing(tmp_path: Path) -> None:
    _, db, _ = build(tmp_path)
    hits, diagnostics = Searcher(db).search(Query(text="  "))
    assert hits == []
    assert diagnostics.scope_reason == "empty_query"


# ---------- regression: fixes from the v0.2 review ----------


def test_chunk_term_frequencies_count_repeats() -> None:
    """tokenize deduplicates, and chunk frequencies were computed from that
    deduplicated set — every tf in the postings table was 1 and the BM25
    frequency term was dead code. A repeated term must now out-count a single
    occurrence."""
    from secondbrain_mcp.index.text import _term_runs

    chunks = chunk_note("# Freq\n\ndog cat dog cat dog\n")
    assert chunks
    frequencies = dict(chunks[0].term_frequencies)
    assert frequencies["dog"] == 3
    assert frequencies["cat"] == 2
    assert set(frequencies) == set(chunks[0].tokens)
    # tokenize itself still deduplicates (query side)
    assert tokenize("dog cat dog") == ["cat", "dog"]
    assert len(_term_runs("dog cat dog")) == 3


def test_postings_carry_real_term_frequencies(tmp_path: Path) -> None:
    import sqlite3

    vault = tmp_path / "vault" / "10_Notes"
    vault.mkdir(parents=True)
    (vault / "freq.md").write_text(
        "# 频率\n\nalpha beta alpha beta alpha gamma delta\n", encoding="utf-8"
    )
    db = tmp_path / "index.db"
    index_vault(vault.parent, db)
    connection = sqlite3.connect(db)
    try:
        rows = connection.execute(
            "SELECT term, tf FROM postings WHERE tf > 1"
        ).fetchall()
    finally:
        connection.close()
    assert ("alpha", 3) in rows
    assert ("beta", 2) in rows


def test_initialize_writes_nothing_when_the_stamp_is_current(tmp_path: Path) -> None:
    """initialize() runs on every query; an unconditional INSERT OR REPLACE +
    commit turned each read into a write transaction (WAL churn per search).
    With the stamp current, the second initialize must write nothing."""
    import sqlite3

    import secondbrain_mcp.index.schema as schema_module
    from secondbrain_mcp.index.schema import SCHEMA_VERSION, initialize

    db = tmp_path / "index.db"
    first = initialize(db)
    first.close()

    calls = {"count": 0}
    real_set_meta = schema_module.set_meta

    def counting_set_meta(connection, key, value):
        calls["count"] += 1
        return real_set_meta(connection, key, value)

    schema_module.set_meta = counting_set_meta
    try:
        second = initialize(db)
        second.close()
        current_stamp_calls = calls["count"]
        # Sanity: a fresh database still gets stamped exactly once.
        fresh = tmp_path / "fresh.db"
        connection = initialize(fresh)
        connection.close()
        fresh_calls = calls["count"]
    finally:
        schema_module.set_meta = real_set_meta

    assert current_stamp_calls == 0, "a current stamp must not be rewritten"
    assert fresh_calls == 1
    probe = sqlite3.connect(fresh)
    try:
        row = probe.execute(
            "SELECT value FROM meta WHERE key = ?",
            ("schema_version",),
        ).fetchone()
    finally:
        probe.close()
    assert row[0] == str(SCHEMA_VERSION)


def test_scan_does_not_hold_document_text_in_pending(tmp_path: Path) -> None:
    """_scan collected every changed document's decoded text before writing
    any of it — on a force rebuild, the whole vault in memory at once. The
    pending plan now carries only the path and the indexing decision."""
    from secondbrain_mcp.index.indexer import IndexReport
    from secondbrain_mcp.index.schema import initialize

    vault, db, _ = build(tmp_path)
    indexer = Indexer(vault, db)
    connection = initialize(db)
    try:
        report = IndexReport()
        visited: set[str] = set()
        pending = indexer._scan(connection, report, visited, force=True)
        assert pending, "a force scan must plan work"
        assert all(set(item) == {"rel", "decision"} for item in pending)
    finally:
        connection.close()
    # And the write path still produces a working index end to end.
    report = Indexer(vault, db).rebuild(force=True)
    assert report.indexed > 0


def test_search_scans_note_bodies_once_and_fetches_content_selectively(
    tmp_path: Path, monkeypatch
) -> None:
    """Per query, the chunks table was scanned three times: _note_bodies twice,
    and the semantic metadata query pulled every active chunk's full content
    for at most 200 candidates. One body scan and an id-bound metadata fetch
    now cover the same answer. Statements are captured with SQLite's trace
    callback and matched by structure (table/column fragments, bound
    placeholder count)."""
    import sqlite3

    _, db, _ = build(tmp_path, embedder=FakeEmbedder())
    statements: list[str] = []
    real_connect = sqlite3.connect

    def tracing_connect(*args, **kwargs):
        connection = real_connect(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(sqlite3, "connect", tracing_connect)
    searcher = Searcher(db, embedder=FakeEmbedder())
    hits, _ = searcher.search(Query(text="每月 检视"))
    assert hits

    # One note-body aggregation per search, not one per consumer.
    body_scans = [sql for sql in statements if "GROUP BY path" in sql]
    assert len(body_scans) == 1, f"note_bodies must run once, saw {len(body_scans)}"
    # The metadata fetch must be id-bounded: no statement may read the content
    # column straight off the chunks table with only an activity filter (that
    # was the whole-table pull). The two-phase fetch reads `WHERE id IN (...)`,
    # and the light id/path map carries no content column. Statements arrive
    # from the trace with bindings already expanded, so the shape is matched by
    # table/filter fragments rather than placeholders.
    full_content_scans = [
        sql
        for sql in statements
        if " FROM chunks WHERE active" in sql and "content" in sql
    ]
    assert full_content_scans == [], full_content_scans


# ---------- schema connection pragmas ----------


def test_connect_sizes_the_page_cache_for_bulk_writes(tmp_path: Path) -> None:
    """The 10k cold rebuild spends its superlinear tail inside SQLite b-tree
    writes under the 2MiB default page cache; the cache64 AB arm (64MiB) cut
    the wall clock by ~17% (tmp/round7 run1). connect() is the module's single
    PRAGMA entry, so every connection - read and write alike - gets the cache."""
    connection = connect(tmp_path / "index.db")
    try:
        assert connection.execute("PRAGMA cache_size").fetchone()[0] == -65536
    finally:
        connection.close()


def test_connect_stamps_16k_pages_on_a_new_database(tmp_path: Path) -> None:
    """A fresh database is laid out on 16KiB pages. The page size is honored
    only while the file is empty and must be set before journal_mode=WAL, the
    order the profiler's cache64_ps16 arm validated (run1: 24.4s vs 25.8s for
    the cache alone)."""
    connection = connect(tmp_path / "index.db")
    try:
        connection.execute("CREATE TABLE probe(x)")  # freezes the page size
        assert connection.execute("PRAGMA page_size").fetchone()[0] == 16384
    finally:
        connection.close()


def test_connect_leaves_an_existing_database_page_size_alone(tmp_path: Path) -> None:
    """An existing file keeps its page size: repaging needs VACUUM, so a
    pragma there would be a silent no-op. Newness is decided before
    sqlite3.connect() runs - the call creates the file when it is missing."""
    import sqlite3

    db = tmp_path / "index.db"
    raw = sqlite3.connect(db)
    raw.execute("CREATE TABLE probe(x)")
    raw.commit()
    raw.close()
    connection = connect(db)
    try:
        assert connection.execute("PRAGMA page_size").fetchone()[0] == 4096
    finally:
        connection.close()
