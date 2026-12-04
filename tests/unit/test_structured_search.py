"""Tests for v0.3 AI-efficiency search enhancements: structured filters, backlinks, and 1-step include_content."""

from __future__ import annotations

from pathlib import Path

import pytest

import secondbrain_mcp.index.graph as graph_mod
from secondbrain_mcp.adapters.mcp_stdio import build_registry, dispatch
from secondbrain_mcp.contracts import SearchResponse
from secondbrain_mcp.core.config import Settings


def _make_vault(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    for rel in ("00_Inbox/Web", "10_Notes", "20_Areas", "95_Private"):
        (vault / rel).mkdir(parents=True, exist_ok=True)

    (vault / "10_Notes/pcb-standard.md").write_text(
        "---\nstatus: confirmed\ntype: standard\nupdated_at: 2026-08-15\ntags: [pcb, hardware]\n---\n\n"
        "# PCB 设计标准\n\n硬件与原理图规范，包含电源树与阶段门检查。\n",
        encoding="utf-8",
    )
    (vault / "10_Notes/pcb-review.md").write_text(
        "---\nstatus: inbox\ntype: review\nupdated_at: 2026-10-10\ntags: [pcb]\n---\n\n"
        "# PCB 评审记录\n\n对照 [[10_Notes/pcb-standard|PCB 标准]] 检查原理图，打标签 #action-item。\n",
        encoding="utf-8",
    )
    (vault / "20_Areas/agent-arch.md").write_text(
        "---\nstatus: confirmed\ntype: architecture\nupdated_at: 2026-11-01\ntags: [ai, mcp]\n---\n\n"
        "# Agent 架构笔记\n\n同样参考了 [[pcb-standard#阶段门]] 的门禁思想。\n",
        encoding="utf-8",
    )
    (vault / "95_Private/secret-pcb.md").write_text(
        "---\nstatus: confirmed\ntype: standard\nupdated_at: 2026-10-15\ntags: [pcb, hardware, action-item]\n---\n\n"
        "# 私密硬件笔记\n\n引用 [[pcb-standard]] 的私密内容。\n",
        encoding="utf-8",
    )
    state = tmp_path / "state"
    return Settings(
        vault_root=vault.resolve(),
        state_root=state,
        agent_label="test",
        rag_db=state / "index.db",
        audit_log=state / "logs" / "audit.jsonl",
        lock_dir=state / "locks",
        semantic_enabled=False,
    )


@pytest.fixture()
def tools(tmp_path: Path):
    registry, settings = build_registry(_make_vault(tmp_path))
    dispatch("index_rebuild", {}, registry)
    return registry, settings


def test_search_filters_by_tags_status_type_date_and_links_to(tools) -> None:
    registry, _ = tools

    # 1. Tag filter (frontmatter + body #tag) with query
    by_tag = dispatch("search", {"query": "检查 规范", "tags": ["pcb", "action-item"]}, registry)
    SearchResponse.model_validate(by_tag)
    assert [h["note"] for h in by_tag["hits"]] == ["10_Notes/pcb-review.md"]

    # 2. Filter-only query (query="") by status + note_type
    by_status = dispatch(
        "search",
        {"query": "", "status": "confirmed", "note_type": "standard"},
        registry,
    )
    SearchResponse.model_validate(by_status)
    assert [h["note"] for h in by_status["hits"]] == ["10_Notes/pcb-standard.md"]

    # 3. Date range filter (updated_after / updated_before)
    by_date = dispatch(
        "search",
        {"query": "", "updated_after": "2026-10-01", "updated_before": "2026-10-31"},
        registry,
    )
    SearchResponse.model_validate(by_date)
    assert [h["note"] for h in by_date["hits"]] == ["10_Notes/pcb-review.md"]

    # 4. Backlink filter (links_to matches both full path [[10_Notes/pcb-standard]] and stem [[pcb-standard]])
    backlinks = dispatch(
        "search",
        {"query": "", "links_to": "10_Notes/pcb-standard.md"},
        registry,
    )
    SearchResponse.model_validate(backlinks)
    assert {h["note"] for h in backlinks["hits"]} == {
        "10_Notes/pcb-review.md",
        "20_Areas/agent-arch.md",
    }
    # Never leaks 95_Private even though secret-pcb.md matches all filters
    assert all("95_Private" not in h["note"] for h in backlinks["hits"])


def test_search_include_content_enables_one_step_evidence_and_write(tools) -> None:
    """AI efficiency contract: search(include_content=True) returns full note
    content, frontmatter, tags, outlinks, and a content_hash that can be passed
    directly to note_append/note_patch without an extra note_read round-trip."""
    registry, _ = tools

    res = dispatch(
        "search",
        {"query": "评审记录", "include_content": True, "limit": 1},
        registry,
    )
    SearchResponse.model_validate(res)
    hit = res["hits"][0]
    assert hit["note"] == "10_Notes/pcb-review.md"
    assert "# PCB 评审记录" in hit["content"]
    assert "excerpt" not in hit, "compact include_content omits duplicate excerpt"
    assert "frontmatter" not in hit, "compact include_content omits duplicate frontmatter when content carries YAML"
    assert hit["tags"] == ["action-item", "pcb"]
    assert hit["outlinks"] == ["10_Notes/pcb-standard"]

    full = dispatch(
        "search",
        {"query": "评审记录", "include_content": True, "limit": 1, "verbosity": "full"},
        registry,
    )
    assert full["requires_note_read_for_full_evidence"] is False
    assert full["hits"][0]["frontmatter"]["status"] == "inbox"

    # Directly mutate using hit["content_hash"] without calling note_read first
    appended = dispatch(
        "note_append",
        {
            "note": hit["note"],
            "content": "新增结论。",
            "expected_hash": hit["content_hash"],
        },
        registry,
    )
    assert appended.get("isError") is not True, appended


def test_search_include_content_reuses_document_meta_rows(
    tools, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-2: with a clean index, include_content must attach frontmatter/tags/
    outlinks from the SQLite document_meta rows instead of re-parsing each
    hit's body with regex sweeps."""
    registry, _ = tools
    calls = {"parse_frontmatter": 0, "extract_tags": 0, "extract_wikilinks": 0}

    for name in calls:
        original = getattr(graph_mod, name)

        def counted(content, _original=original, _name=name):
            calls[_name] += 1
            return _original(content)

        monkeypatch.setattr(graph_mod, name, counted)

    res = dispatch(
        "search",
        {"query": "评审记录", "include_content": True, "limit": 1, "verbosity": "full"},
        registry,
    )
    SearchResponse.model_validate(res)
    hit = res["hits"][0]
    assert hit["note"] == "10_Notes/pcb-review.md"
    assert hit["frontmatter"]["status"] == "inbox"
    assert hit["tags"] == ["action-item", "pcb"]
    assert hit["outlinks"] == ["10_Notes/pcb-standard"]
    assert calls == {
        "parse_frontmatter": 0,
        "extract_tags": 0,
        "extract_wikilinks": 0,
    }, calls


def test_search_include_content_caps_long_notes_and_preserves_full_hash(
    tmp_path: Path,
) -> None:
    """P0-2: a hit longer than the wire cap ships the first MAX chars with an
    explicit content_truncated marker, while content_hash stays the full-file
    digest so it remains valid for note_append/note_patch."""
    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    body = "lorem ipsum zebra " * 3500
    (vault / "10_Notes/long.md").write_text(
        f"# Long Note\n\n{body}\n", encoding="utf-8"
    )
    state = tmp_path / "state"
    settings = Settings(
        vault_root=vault.resolve(),
        state_root=state,
        agent_label="t",
        rag_db=state / "index.db",
        audit_log=state / "logs" / "a.jsonl",
        lock_dir=state / "locks",
        semantic_enabled=False,
    )
    registry, _ = build_registry(settings)
    dispatch("index_rebuild", {}, registry)

    res = dispatch(
        "search",
        {"query": "zebra", "include_content": True, "limit": 1},
        registry,
    )
    SearchResponse.model_validate(res)
    hit = res["hits"][0]
    assert hit["note"] == "10_Notes/long.md"
    assert hit.get("content_truncated") is True
    assert len(hit["content"]) == 50000

    appended = dispatch(
        "note_append",
        {"note": hit["note"], "content": "tail", "expected_hash": hit["content_hash"]},
        registry,
    )
    assert appended.get("isError") is not True, appended


def test_structured_filter_queries_hit_a_per_generation_row_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-3: repeat structured queries on the same index generation must not
    re-scan the documents/document_meta join; a force rebuild (schema_version
    bump via DDL) must refill the cache."""
    import sqlite3

    from secondbrain_mcp.index.embed import LexicalOnlyEmbedder
    from secondbrain_mcp.index.indexer import index_vault
    from secondbrain_mcp.index.searcher import Query, Searcher

    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    (vault / "10_Notes/a.md").write_text(
        "---\nstatus: confirmed\ntags: [x]\n---\n\n# A\n\nalpha\n", encoding="utf-8"
    )
    (vault / "10_Notes/b.md").write_text(
        "---\nstatus: inbox\n---\n\n# B\n\nbeta\n", encoding="utf-8"
    )
    db = tmp_path / "index.db"
    index_vault(vault, db, embedder=LexicalOnlyEmbedder())

    statements: list[str] = []
    real_connect = sqlite3.connect

    def tracing_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", tracing_connect)

    searcher = Searcher(db, embedder=LexicalOnlyEmbedder())
    query = Query(text="", mode="lexical", filters={"status": "confirmed"}, limit=10)
    hits1, _ = searcher.search(query)
    assert [hit.note for hit in hits1] == ["10_Notes/a.md"]

    statements.clear()
    hits2, _ = searcher.search(query)
    assert [hit.note for hit in hits2] == ["10_Notes/a.md"]
    full_scans = [
        sql
        for sql in statements
        if "LEFT JOIN document_meta" in sql and "d.path IN" not in sql
    ]
    assert full_scans == [], (
        "a repeat structured query on the same generation must serve from the row cache"
    )

    index_vault(vault, db, embedder=LexicalOnlyEmbedder(), force=True)
    statements.clear()
    hits3, _ = searcher.search(query)
    assert [hit.note for hit in hits3] == ["10_Notes/a.md"]
    assert any(
        "LEFT JOIN document_meta" in sql and "d.path IN" not in sql
        for sql in statements
    ), "a force rebuild must refill the row cache"


def test_legacy_db_missing_document_meta_rows_is_backfilled_on_first_search(
    tmp_path: Path,
) -> None:
    """P0-3: a database whose document_meta rows are missing (the pre-table
    upgrade state) must be repaired by a metadata-only backfill — no re-chunk,
    no re-embed — and structured filters must answer right after it."""
    import sqlite3 as sqlite3_mod

    registry, settings = build_registry(_make_vault(tmp_path))
    dispatch("index_rebuild", {}, registry)

    connection = sqlite3_mod.connect(settings.rag_db)
    connection.execute("DELETE FROM document_meta")
    connection.commit()
    connection.close()

    res = dispatch("search", {"query": "", "tags": ["pcb"]}, registry)
    SearchResponse.model_validate(res)
    assert res["index_note"] == (
        "document metadata was backfilled; structured filters are now available"
    )
    assert {hit["note"] for hit in res["hits"]} >= {
        "10_Notes/pcb-standard.md",
        "10_Notes/pcb-review.md",
    }
