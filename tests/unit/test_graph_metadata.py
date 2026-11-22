"""Unit tests for index/graph.py and SQLite document_meta persistence."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from secondbrain_mcp.index.graph import (
    extract_section,
    extract_tags,
    extract_wikilinks,
    link_matches_target,
    load_tags_map,
    parse_frontmatter,
)
from secondbrain_mcp.index.indexer import index_vault


def test_parse_frontmatter_handles_scalars_inline_lists_and_multiline_lists() -> None:
    content = (
        "---\n"
        'status: "confirmed"\n'
        "type: research-report\n"
        "updated_at: 2026-10-20\n"
        "agent_generated: true\n"
        "confidence: 0.95\n"
        "tags: [Review, PCB/Design, 'second-brain']\n"
        "aliases:\n"
        "  - 别名一\n"
        "  - 别名二\n"
        "---\n\n"
        "# 正文标题\n\n内容。\n"
    )
    fm = parse_frontmatter(content)
    assert fm["status"] == "confirmed"
    assert fm["type"] == "research-report"
    assert fm["updated_at"] == "2026-10-20"
    assert fm["agent_generated"] is True
    assert fm["confidence"] == 0.95
    assert fm["tags"] == ["Review", "PCB/Design", "second-brain"]
    assert fm["aliases"] == ["别名一", "别名二"]


def test_extract_tags_merges_frontmatter_and_body_ignoring_code_and_urls() -> None:
    content = (
        "---\n"
        "tags: [Review, #Inbox]\n"
        "---\n\n"
        "# 标题不是标签\n\n"
        "正文里有 #Architecture 和中文标签 #第二大脑/优化，还有 URL https://example.com/a#anchor 不算标签。\n"
        "行内代码 `#not_a_tag` 以及纯数字 #123 也不算。\n"
        "```python\n"
        "# 注释不是标签\n"
        "x = '#also_not_a_tag'\n"
        "```\n"
    )
    tags = extract_tags(content)
    assert tags == ["architecture", "inbox", "review", "第二大脑/优化"]


def test_extract_wikilinks_normalizes_targets_and_ignores_embeds_and_code() -> None:
    content = (
        "参考 [[10_Notes/watering-schedule.md|浇水计划]] 与 [[PCB-Standard#阶段门|阶段门]]。\n"
        "同页锚点 [[#本地小节]] 与图片 ![[diagram.png]] 不计入笔记出链。\n"
        "代码块里的 `[[fake-inline]]` 和:\n"
        "```\n"
        "[[fake-fenced]]\n"
        "```\n"
        "以及重复引用 [[watering-schedule]]。\n"
    )
    links = extract_wikilinks(content)
    assert links == ["10_Notes/watering-schedule", "PCB-Standard", "watering-schedule"]


def test_link_matches_target_by_rel_path_or_stem_case_insensitively() -> None:
    target = "10_Notes/Watering-Schedule.md"
    assert link_matches_target("10_Notes/watering-schedule", target) is True
    assert link_matches_target("watering-schedule", target) is True
    assert link_matches_target("Watering-Schedule.md", target) is True
    assert link_matches_target("20_Areas/watering-schedule", target) is False
    assert link_matches_target("other-note", target) is False


def test_extract_section_slices_heading_with_subsections() -> None:
    content = (
        "---\nstatus: confirmed\n---\n\n"
        "# 总标题\n\n导言。\n\n"
        "## 阶段门\n\n阶段说明第一行。\n\n"
        "### 子阶段 A\n\n子阶段细节。\n\n"
        "## 下一个同级节\n\n后续内容。\n"
    )
    sliced = extract_section(content, "阶段门")
    assert sliced is not None
    heading, text = sliced
    assert heading == "阶段门"
    assert "阶段说明第一行。" in text
    assert "### 子阶段 A" in text
    assert "子阶段细节。" in text
    assert "下一个同级节" not in text
    assert extract_section(content, "不存在的章节") is None


def test_indexer_populates_and_backfills_document_meta_table(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    (vault / "95_Private").mkdir(parents=True)
    (vault / "10_Notes/a.md").write_text(
        "---\nstatus: confirmed\ntype: decision\ntags: [arch]\n---\n\n"
        "# Note A\n\nLinks to [[10_Notes/b|Note B]] and has #perf tag.\n",
        encoding="utf-8",
    )
    (vault / "10_Notes/b.md").write_text(
        "---\nstatus: inbox\n---\n\n# Note B\n\nBody text.\n",
        encoding="utf-8",
    )
    (vault / "95_Private/secret.md").write_text(
        "---\nstatus: secret\ntags: [leak]\n---\n\n# Secret\n\n[[10_Notes/b]]\n",
        encoding="utf-8",
    )
    db = tmp_path / "index.db"
    index_vault(vault, db)

    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    try:
        rows = {
            row["path"]: row
            for row in conn.execute("SELECT * FROM document_meta").fetchall()
        }
        assert "95_Private/secret.md" not in rows
        assert "10_Notes/a.md" in rows
        row_a = rows["10_Notes/a.md"]
        assert row_a["status"] == "confirmed"
        assert row_a["note_type"] == "decision"
        assert json.loads(row_a["tags_json"]) == ["arch", "perf"]
        assert json.loads(row_a["outlinks_json"]) == ["10_Notes/b"]

        # Simulate legacy DB missing a document_meta row: warm scan must detect and backfill it
        conn.execute("DELETE FROM document_meta WHERE path = '10_Notes/a.md'")
        conn.commit()
    finally:
        conn.close()

    report = index_vault(vault, db)
    assert report.indexed == 1

    conn = sqlite3.connect(db)
    try:
        count = conn.execute(
            "SELECT COUNT(*) FROM document_meta WHERE path = '10_Notes/a.md'"
        ).fetchone()[0]
        assert count == 1
    finally:
        conn.close()


def test_load_tags_map_refuses_private_rows(tmp_path: Path) -> None:
    """Review Major-2: load_tags_map is the one meta loader without a
    read_allowed filter — the same defense-in-depth every sibling applies
    (load_active_meta_rows refuses private rows at load time). A hand-seeded
    private row must not surface in the mapping."""
    from secondbrain_mcp.index.schema import initialize

    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    (vault / "10_Notes/open.md").write_text(
        "---\ntags: [alpha]\n---\n\n# Open\n\nbody\n", encoding="utf-8"
    )
    db = tmp_path / "index.db"
    index_vault(vault, db)

    connection = initialize(db)
    try:
        connection.execute(
            "INSERT INTO document_meta(path, status, note_type, tags_json,"
            " outlinks_json, frontmatter_json) VALUES(?, '', '', ?, '[]', '{}')",
            ("95_Private/secret.md", '["leak"]'),
        )
        connection.commit()
    finally:
        connection.close()

    mapping = load_tags_map(db)
    assert mapping is not None
    assert "95_Private/secret.md" not in mapping
    assert mapping["10_Notes/open.md"] == ["alpha"]


def test_load_tags_map_stands_down_for_per_path_markers(tmp_path: Path) -> None:
    """Review Major-1 (loader side): while per-path markers are pending, the
    tags map may be stale for exactly those notes, so the loader must return
    None and force the caller's disk fallback."""
    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    (vault / "10_Notes/a.md").write_text(
        "---\ntags: [alpha]\n---\n\n# A\n\nbody\n", encoding="utf-8"
    )
    db = tmp_path / "index.db"
    index_vault(vault, db)

    assert load_tags_map(db) == {"10_Notes/a.md": ["alpha"]}
    (db.parent / "index-dirty-paths").mkdir(parents=True, exist_ok=True)
    (db.parent / "index-dirty-paths" / "x.marker").write_text(
        "10_Notes/a.md", encoding="utf-8"
    )
    assert load_tags_map(db) is None


def test_load_note_graph_meta_prefilters_outlink_rows_before_json_loads(
    tmp_path: Path, monkeypatch
) -> None:
    """Backlink discovery must not json.loads the outlinks of every document
    in the vault: rows whose JSON cannot contain the target stem are skipped
    before parsing. link_matches_target only accepts an outlink whose text
    contains the target's stem (full-path or bare-stem form both end in it),
    so the skip is a necessary-condition filter — it can never drop a true
    backlink. The lowering is Python's (Unicode-correct); SQLite's lower()
    folds ASCII only and would have dropped non-ASCII-cased outlinks."""
    import secondbrain_mcp.index.graph as graph_mod
    from secondbrain_mcp.index.embed import LexicalOnlyEmbedder
    from secondbrain_mcp.index.schema import connect

    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    (vault / "10_Notes/target.md").write_text("# Target\n\nbody\n", encoding="utf-8")
    (vault / "10_Notes/linker.md").write_text(
        "# Linker\n\nsee [[target]]\n", encoding="utf-8"
    )
    for i in range(20):
        (vault / f"10_Notes/other-{i}.md").write_text(
            f"# Other {i}\n\nsee [[unrelated-{i}]]\n", encoding="utf-8"
        )
    db = tmp_path / "index.db"
    index_vault(vault, db, embedder=LexicalOnlyEmbedder())

    loads = {"n": 0}
    original_loads = graph_mod.json.loads

    def counting_loads(*args, **kwargs):
        loads["n"] += 1
        return original_loads(*args, **kwargs)

    monkeypatch.setattr(graph_mod.json, "loads", counting_loads)
    conn = connect(db)
    try:
        _, _, _, backlinks = graph_mod.load_note_graph_meta(
            conn, "10_Notes/target.md", "# Target\n\nbody\n"
        )
    finally:
        conn.close()
    assert backlinks == ["10_Notes/linker.md"]
    assert loads["n"] <= 2, (
        f"json.loads ran {loads['n']} times — once per vault row, not per candidate"
    )


def test_load_tags_map_scopes_rows_to_the_requested_folder(tmp_path: Path) -> None:
    """A folder-scoped tag map must read only that subtree's rows — and the
    LIKE pattern must escape % and _ so a folder named with wildcards matches
    literally (web_old must not match a sibling webXold)."""
    vault = tmp_path / "vault"
    (vault / "web_old").mkdir(parents=True)
    (vault / "webXold").mkdir(parents=True)
    (vault / "elsewhere").mkdir(parents=True)
    (vault / "web_old/note.md").write_text(
        "---\ntags: [old]\n---\n\n# Old\n\nbody\n", encoding="utf-8"
    )
    (vault / "webXold/note.md").write_text(
        "---\ntags: [sibling]\n---\n\n# Sibling\n\nbody\n", encoding="utf-8"
    )
    (vault / "elsewhere/note.md").write_text(
        "---\ntags: [far]\n---\n\n# Far\n\nbody\n", encoding="utf-8"
    )
    db = tmp_path / "index.db"
    index_vault(vault, db)

    mapping = load_tags_map(db, folder_prefix="web_old")
    assert mapping == {"web_old/note.md": ["old"]}, mapping
