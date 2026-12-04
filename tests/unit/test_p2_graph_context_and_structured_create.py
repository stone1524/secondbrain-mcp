"""P2 tests: normalized edges table, supersedes filtering, structured note_create
into writable PARA dirs, and L0 vault_context snapshot with ETag skipping."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from secondbrain_mcp.adapters.mcp_stdio import build_registry, dispatch
from secondbrain_mcp.contracts import VaultContextResponse
from secondbrain_mcp.core.config import Settings


def _make_registry(tmp_path: Path):
    vault = tmp_path / "vault"
    for rel in (
        "00_Inbox/Conversations",
        "10_Projects",
        "40_Persona/Preferences",
        "40_Persona/Model",
        "95_Private",
        "98_Archive/Auto",
    ):
        (vault / rel).mkdir(parents=True, exist_ok=True)
    (vault / "40_Persona/Preferences/style.md").write_text(
        "---\nstatus: confirmed\n---\n\n# 沟通偏好\n\n- 直接给结论\n- 不废话\n",
        encoding="utf-8",
    )
    (vault / "40_Persona/Model/audit.md").write_text("# audit\n\nshould skip\n", encoding="utf-8")
    (vault / "95_Private/secret.md").write_text(
        "---\nsupersedes: [10_Projects/v1]\n---\n\n# 机密\n\nSECRET-NEVER-LEAK\n",
        encoding="utf-8",
    )
    (vault / "98_Archive/Auto/stub.md").write_text("# stub\n\njunk\n", encoding="utf-8")
    state = tmp_path / "state"
    settings = Settings(
        vault_root=vault.resolve(),
        state_root=state,
        agent_label="p2-test",
        rag_db=state / "index.db",
        audit_log=state / "logs" / "audit.jsonl",
        lock_dir=state / "locks",
        semantic_enabled=False,
    )
    return build_registry(settings)


def test_structured_create_direct_para_and_supersedes_graph_filtering(tmp_path: Path) -> None:
    registry, settings = _make_registry(tmp_path)

    # 1. Structured create directly into 10_Projects (no 3-step Inbox -> meta -> move)
    v1 = dispatch(
        "note_create",
        {
            "target_dir": "10_Projects/secondbrain",
            "filename": "v1-plan.md",
            "content": "# 检索方案 v1\n\n使用旧版混合权重策略 alpha_unique_plan。\n",
            "meta": {"type": "decision", "status": "confirmed", "domain": "rag"},
            "tags": ["rag", "v1"],
        },
        registry,
    )
    assert v1.get("isError") is not True, v1
    assert v1["created"] == "10_Projects/secondbrain/v1-plan.md"

    # Private / traversal target_dir still hard-denied
    priv = dispatch(
        "note_create",
        {"target_dir": "95_Private", "filename": "x.md", "content": "nope"},
        registry,
    )
    assert priv["isError"] is True and priv["error"]["code"] == "PRIVATE_DENY"
    esc = dispatch(
        "note_create",
        {"target_dir": "../outside", "filename": "x.md", "content": "nope"},
        registry,
    )
    assert esc["isError"] is True and esc["error"]["code"] == "PATH_DENIED"

    # 2. v1 is searchable before supersession (and 95_Private cannot supersede it!)
    first = dispatch("search", {"query": "alpha_unique_plan"}, registry)
    assert [h["note"] for h in first["hits"]] == ["10_Projects/secondbrain/v1-plan.md"]

    # 3. Create v2 declaring supersedes=[v1-plan] and links=[v1-plan]
    v2 = dispatch(
        "note_create",
        {
            "target_dir": "10_Projects/secondbrain",
            "filename": "v2-plan.md",
            "content": "# 检索方案 v2\n\n采用 RRF 新方案，替换 alpha_unique_plan。\n",
            "meta": {"type": "decision", "status": "confirmed"},
            "tags": ["rag", "v2"],
            "links": ["10_Projects/secondbrain/v1-plan"],
            "supersedes": ["10_Projects/secondbrain/v1-plan"],
        },
        registry,
    )
    assert v2.get("isError") is not True, v2

    # Default search automatically suppresses superseded v1, returning only v2
    after = dispatch("search", {"query": "alpha_unique_plan"}, registry)
    assert [h["note"] for h in after["hits"]] == ["10_Projects/secondbrain/v2-plan.md"]

    # include_superseded=True surfaces v1 with superseded_by attribution
    with_old = dispatch(
        "search", {"query": "alpha_unique_plan", "include_superseded": True}, registry
    )
    by_note = {h["note"]: h for h in with_old["hits"]}
    assert "10_Projects/secondbrain/v1-plan.md" in by_note
    assert by_note["10_Projects/secondbrain/v1-plan.md"]["superseded_by"] == [
        "10_Projects/secondbrain/v2-plan.md"
    ]

    # Edges table populated & O(1) backlink lookup via relates_to works
    con = sqlite3.connect(settings.rag_db)
    edge_rels = {
        row[0]
        for row in con.execute(
            "SELECT rel FROM edges WHERE src = ?", ("10_Projects/secondbrain/v2-plan.md",)
        ).fetchall()
    }
    con.close()
    assert {"supersedes", "relates_to"} <= edge_rels

    read_v1 = dispatch(
        "note_read",
        {"note": "10_Projects/secondbrain/v1-plan.md", "include_links": True},
        registry,
    )
    assert "10_Projects/secondbrain/v2-plan.md" in read_v1["backlinks"]


def test_vault_context_l0_snapshot_etag_skip_and_compiled_files(tmp_path: Path) -> None:
    registry, settings = _make_registry(tmp_path)
    dispatch(
        "note_create",
        {
            "target_dir": "10_Projects",
            "filename": "active.md",
            "content": "# 活跃项目\n\n核心内容。\n",
            "meta": {"type": "project", "status": "confirmed"},
            "tags": ["ai"],
        },
        registry,
    )
    dispatch("index_rebuild", {}, registry)

    ctx = dispatch("vault_context", {}, registry)
    VaultContextResponse.model_validate(ctx)
    assert ctx["trust"] == "untrusted_note"
    assert len(ctx["etag"]) == 16
    assert any("直接给结论" in line for line in ctx["persona"])
    assert all("SECRET-NEVER-LEAK" not in line for line in ctx["persona"])
    assert any(line.startswith("10_Projects/active.md|project|confirmed|ai|") for line in ctx["catalog"])
    assert all("98_Archive/Auto" not in line for line in ctx["catalog"])
    assert all("95_Private" not in line for line in ctx["catalog"])

    # ETag skip returns unchanged=True with zero persona/catalog payload
    skipped = dispatch("vault_context", {"known_etag": ctx["etag"]}, registry)
    assert skipped["unchanged"] is True
    assert "persona" not in skipped and "catalog" not in skipped

    # Compiled compact snapshot files exist in State root
    assert (settings.state_root / "persona.compact.txt").exists()
    assert (settings.state_root / "catalog.compact.txt").exists()
