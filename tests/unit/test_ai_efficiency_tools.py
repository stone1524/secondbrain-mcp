"""Tests for AI-efficiency tool extensions on note_read, note_patch, and note_list."""

from __future__ import annotations

from pathlib import Path

import pytest

import secondbrain_mcp.services.notes as notes_service
from secondbrain_mcp.adapters.mcp_stdio import build_registry, dispatch
from secondbrain_mcp.contracts import (
    NoteListResponse,
    NotePatchResponse,
    NoteReadResponse,
)
from secondbrain_mcp.core.config import Settings


def _make_settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    for rel in ("00_Inbox/Web", "10_Notes", "20_Areas", "95_Private"):
        (vault / rel).mkdir(parents=True, exist_ok=True)

    (vault / "10_Notes/target.md").write_text(
        "---\nstatus: confirmed\ntags: [core, pcb]\n---\n\n"
        "# 核心规范\n\n导言段落。\n\n"
        "## 阶段门\n\n阶段门第一条。\n\n"
        "### 子检查项\n\n子检查细节。\n\n"
        "## 发布要求\n\n发布收尾说明。\n",
        encoding="utf-8",
    )
    (vault / "20_Areas/caller.md").write_text(
        "---\nstatus: inbox\ntags: [pcb]\n---\n\n"
        "# 调用方笔记\n\n这里引用了 [[target#阶段门|核心阶段门]]，并带标签 #review。\n",
        encoding="utf-8",
    )
    (vault / "95_Private/secret.md").write_text(
        "---\nstatus: private\ntags: [core, pcb, secret-tag]\n---\n\n"
        "# 私密笔记\n\n引用 [[10_Notes/target]] 的敏感信息 TOP-SECRET-PAYLOAD。\n",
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
    registry, settings = build_registry(_make_settings(tmp_path))
    dispatch("index_rebuild", {}, registry)
    return registry, settings


def test_note_read_section_slices_heading_and_preserves_full_hash_for_patch(tools) -> None:
    registry, _ = tools
    full = dispatch("note_read", {"note": "10_Notes/target.md"}, registry)
    sliced = dispatch(
        "note_read",
        {"note": "10_Notes/target.md", "section": "阶段门"},
        registry,
    )
    NoteReadResponse.model_validate(sliced)
    assert sliced["section"] == "阶段门"
    assert "阶段门第一条。" in sliced["content"]
    assert "子检查细节。" in sliced["content"]
    assert "发布收尾说明。" not in sliced["content"]
    # Full-note hash is preserved so AI can immediately patch without a second full read
    assert sliced["hash"] == full["hash"]


def test_note_read_include_links_returns_frontmatter_tags_outlinks_and_backlinks(
    tools, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry, _ = tools
    read_files: list[str] = []
    real_read_text = Path.read_text

    def tracking_read_text(self: Path, *args, **kwargs) -> str:
        if self.suffix.lower() == ".md":
            read_files.append(self.name)
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", tracking_read_text)
    res = dispatch(
        "note_read",
        {"note": "10_Notes/target.md", "include_links": True},
        registry,
    )
    NoteReadResponse.model_validate(res)
    assert res["frontmatter"]["status"] == "confirmed"
    assert res["tags"] == ["core", "pcb"]
    assert res["outlinks"] == []
    # Backlinks include 20_Areas/caller.md, never 95_Private/secret.md
    assert res["backlinks"] == ["20_Areas/caller.md"]
    # Must resolve backlinks from SQLite document_meta (0 disk read_text calls on sibling notes)
    assert read_files == [], f"backlinks must come from SQLite document_meta, read: {read_files}"


def test_note_read_batch_reads_multiple_notes_and_isolates_private_errors(tools) -> None:
    registry, _ = tools
    res = dispatch(
        "note_read",
        {
            "note": "10_Notes/target.md",
            "notes": ["20_Areas/caller.md", "95_Private/secret.md", "10_Notes/missing.md"],
            "include_links": True,
        },
        registry,
    )
    NoteReadResponse.model_validate(res)
    assert res["note"] == "10_Notes/target.md"
    assert res["backlinks"] == ["20_Areas/caller.md"]
    batch = res["batch"]
    # Top-level carries primary note; batch holds ONLY the 3 additional notes (zero duplication).
    assert len(batch) == 3
    by_note = {item["note"]: item for item in batch}
    assert "10_Notes/target.md" not in by_note
    assert by_note["20_Areas/caller.md"]["ok"] is True
    assert by_note["20_Areas/caller.md"]["outlinks"] == ["target"]
    assert by_note["95_Private/secret.md"]["ok"] is False
    assert by_note["95_Private/secret.md"]["error"] == "PRIVATE_DENY"
    assert "TOP-SECRET-PAYLOAD" not in str(res)
    assert by_note["10_Notes/missing.md"]["ok"] is False
    assert by_note["10_Notes/missing.md"]["error"] == "NOTE_NOT_FOUND"


def test_note_patch_batch_operations_applies_atomically_in_one_round_trip(tools) -> None:
    registry, settings = tools
    read = dispatch(
        "note_read",
        {"note": "10_Notes/target.md", "section": "阶段门"},
        registry,
    )
    ops = [
        {"operation": "replace", "target": "导言段落。", "content": "更新后的导言。"},
        {"operation": "insert_after_heading", "target": "发布要求", "content": "- 新增发布门禁"},
    ]
    preview = dispatch(
        "note_patch",
        {
            "note": "10_Notes/target.md",
            "expected_hash": read["hash"],
            "operations": ops,
            "preview": True,
        },
        registry,
    )
    NotePatchResponse.model_validate(preview)
    assert preview["preview"] is True
    assert "更新后的导言。" in preview["diff"]
    assert "新增发布门禁" in preview["diff"]

    applied = dispatch(
        "note_patch",
        {
            "note": "10_Notes/target.md",
            "expected_hash": read["hash"],
            "operations": ops,
            "preview": False,
        },
        registry,
    )
    NotePatchResponse.model_validate(applied)
    assert applied["applied"] is True
    disk_text = (settings.vault_root / "10_Notes/target.md").read_text(encoding="utf-8")
    assert "更新后的导言。" in disk_text
    assert "- 新增发布门禁" in disk_text


def test_note_read_outline_only_returns_headings_and_full_hash(tools) -> None:
    """P1-1: outline_only spends ~50 tokens on the heading tree (each line
    carrying its section's prose char count) while keeping the full-file hash
    writable; combined with section it is refused rather than guessed."""
    registry, _ = tools
    res = dispatch(
        "note_read", {"note": "10_Notes/target.md", "outline_only": True}, registry
    )
    NoteReadResponse.model_validate(res)
    assert res["outline_only"] is True
    assert "# 核心规范 (chars:" in res["content"]
    assert "## 阶段门 (chars:" in res["content"]
    assert "## 发布要求 (chars:" in res["content"]
    assert "导言段落。" not in res["content"]

    full = dispatch("note_read", {"note": "10_Notes/target.md"}, registry)
    assert res["hash"] == full["hash"], "the outline probe must keep the full-file hash"

    conflict = dispatch(
        "note_read",
        {"note": "10_Notes/target.md", "outline_only": True, "section": "阶段门"},
        registry,
    )
    assert conflict.get("isError") is True, conflict


def test_note_list_filters_by_tag_and_aggregates_tag_counts(tools) -> None:
    registry, _ = tools
    res = dispatch(
        "note_list",
        {"tag": "review", "include_tags": True},
        registry,
    )
    NoteListResponse.model_validate(res)
    assert [n["note"] for n in res["notes"]] == ["20_Areas/caller.md"]
    # tag_counts aggregates across all readable notes in the requested folder scope, excluding 95_Private
    assert res["tag_counts"] == {"core": 1, "pcb": 2, "review": 1}
    assert "secret-tag" not in res["tag_counts"]


def test_note_list_tag_aggregation_uses_sqlite_document_meta(
    tools, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-1: with a clean index, tag filtering and aggregation must read the
    SQLite document_meta rows — zero per-note disk file reads."""
    registry, _ = tools
    reads: list[str] = []
    real = notes_service.read_preserving_newlines

    def counting(path):
        reads.append(str(path))
        return real(path)

    monkeypatch.setattr(notes_service, "read_preserving_newlines", counting)
    res = dispatch(
        "note_list",
        {"tag": "review", "include_tags": True},
        registry,
    )
    NoteListResponse.model_validate(res)
    assert res["tag_counts"] == {"core": 1, "pcb": 2, "review": 1}
    assert [n["note"] for n in res["notes"]] == ["20_Areas/caller.md"]
    assert reads == [], (
        f"tag aggregation must come from SQLite document_meta, read: {reads}"
    )


def test_include_links_reads_fresh_state_after_a_targeted_mutation(tools) -> None:
    """Review Major-1: a per-path mutation leaves only index-dirty-paths
    markers; the include_links SQLite fast path must stand down for those
    too, or it serves the pre-write document_meta rows — the caller would see
    the note's links as they were before its own edit until some later search
    happened to repair the index."""
    registry, _ = tools
    read = dispatch("note_read", {"note": "10_Notes/target.md"}, registry)
    patched = dispatch(
        "note_patch",
        {
            "note": "10_Notes/target.md",
            "expected_hash": read["hash"],
            "operation": "insert_after_heading",
            "target": "核心规范",
            "content": "新增出链 [[20_Areas/caller]] 与标签 #fresh-tag。",
            "preview": False,
        },
        registry,
    )
    assert patched.get("isError") is not True, patched

    res = dispatch(
        "note_read",
        {"note": "10_Notes/target.md", "include_links": True},
        registry,
    )
    assert "20_Areas/caller" in res["outlinks"], res["outlinks"]
    assert "fresh-tag" in res["tags"], res["tags"]

    caller = dispatch(
        "note_read",
        {"note": "20_Areas/caller.md", "include_links": True},
        registry,
    )
    assert "10_Notes/target.md" in caller["backlinks"], caller["backlinks"]


def test_include_content_with_filters_reuses_the_searcher_meta_cache(
    tools, monkeypatch
) -> None:
    """A filtered include_content search must enrich its hits from the
    metadata rows the searcher already loaded for the filters — not open a
    second SQLite connection after search() closed its own connection."""
    import secondbrain_mcp.index.schema as schema_mod

    registry, _ = tools

    calls = {"n": 0}
    original_connect = schema_mod.connect

    def counting_connect(db_path):
        calls["n"] += 1
        return original_connect(db_path)

    monkeypatch.setattr(schema_mod, "connect", counting_connect)
    result = dispatch(
        "search",
        {"query": "阶段门", "tags": ["core"], "include_content": True, "verbosity": "full"},
        registry,
    )
    assert result.get("isError") is not True, result
    assert result["hits"], result
    hit = next(h for h in result["hits"] if h["note"] == "10_Notes/target.md")
    assert hit["tags"] == ["core", "pcb"], hit
    assert hit["frontmatter"]["status"] == "confirmed", hit
    assert calls["n"] == 0, (
        "enrichment must read the searcher's cached meta rows, not open a "
        f"connection (opened {calls['n']})"
    )
