"""P1 AI-first compact protocol regression tests."""

from __future__ import annotations

import os
import time
from pathlib import Path

from secondbrain_mcp.adapters.mcp_stdio import build_registry, dispatch
from secondbrain_mcp.core.audit import AuditLog
from secondbrain_mcp.core.config import Settings
from secondbrain_mcp.core.hashing import SHORT_HASH_LEN, sha256_bytes


def _setup(tmp_path: Path):
    vault = tmp_path / "vault"
    for rel in ("00_Inbox/Web", "10_Projects", "40_Persona/Model"):
        (vault / rel).mkdir(parents=True, exist_ok=True)
    (vault / "10_Projects/spec.md").write_text(
        "---\ntype: standard\nstatus: confirmed\ntags: [arch, p1]\n---\n\n"
        "# 系统规格\n\n导言。\n\n## 核心机制\n\n第一条核心机制详细说明。\n\n## 附录\n\n"
        + "很长的附录内容。" * 200
        + "\n",
        encoding="utf-8",
    )
    (vault / "00_Inbox/Web/old-inbox.md").write_text(
        "---\nstatus: inbox\n---\n\n# 旧收集\n\n内容。\n", encoding="utf-8"
    )
    # Age old-inbox.md by 40 days (> 30d Q9 threshold, < 90d old threshold)
    aged = time.time() - 40 * 86400
    os.utime(vault / "00_Inbox/Web/old-inbox.md", (aged, aged))

    state = tmp_path / "state"
    settings = Settings(
        vault_root=vault.resolve(),
        state_root=state,
        agent_label="p1-test",
        rag_db=state / "index.db",
        audit_log=state / "logs" / "audit.jsonl",
        lock_dir=state / "locks",
        semantic_enabled=False,
    )
    registry, settings = build_registry(settings)
    dispatch("index_rebuild", {}, registry)
    return registry, settings


def test_short_hash_known_hash_skip_and_fields_selector(tmp_path: Path) -> None:
    registry, settings = _setup(tmp_path)
    note = "10_Projects/spec.md"
    full_hex = sha256_bytes((settings.vault_root / note).read_bytes())

    read = dispatch("note_read", {"note": note}, registry)
    assert len(read["hash"]) == SHORT_HASH_LEN
    assert full_hex.startswith(read["hash"])
    assert "offset" not in read and "truncated" not in read and "vault_root" not in read

    # ETag skip via known_hash
    skipped = dispatch("note_read", {"note": note, "known_hash": read["hash"]}, registry)
    assert skipped["unchanged"] is True
    assert "content" not in skipped

    # Also accepts full 64-hex for backwards compatibility
    skipped_full = dispatch("note_read", {"note": note, "known_hash": full_hex}, registry)
    assert skipped_full["unchanged"] is True

    # fields=['hash'] returns zero content
    hash_only = dispatch("note_read", {"note": note, "fields": ["hash"]}, registry)
    assert hash_only["hash"] == read["hash"]
    assert "content" not in hash_only


def test_patch_applies_in_one_step_without_diff_and_conflict_returns_actual_hash(
    tmp_path: Path,
) -> None:
    registry, settings = _setup(tmp_path)
    note = "10_Projects/spec.md"
    read = dispatch("note_read", {"note": note}, registry)

    # Default preview=False applies immediately in 1 round-trip with zero diff echo
    applied = dispatch(
        "note_patch",
        {
            "note": note,
            "expected_hash": read["hash"],
            "operation": "replace",
            "target": "第一条核心机制详细说明。",
            "content": "升级后的核心机制。",
        },
        registry,
    )
    assert applied.get("isError") is not True, applied
    assert applied["applied"] is True
    assert applied["ops"] == 1
    assert "diff" not in applied
    assert "升级后的核心机制。" in (settings.vault_root / note).read_text(encoding="utf-8")

    # Stale hash returns HASH_CONFLICT carrying the live actual_hash for 1-step recovery
    conflict = dispatch(
        "note_patch",
        {
            "note": note,
            "expected_hash": read["hash"],
            "operation": "replace",
            "target": "升级后的核心机制。",
            "content": "二次修改。",
        },
        registry,
    )
    assert conflict["isError"] is True
    assert conflict["error"]["code"] == "HASH_CONFLICT"
    assert conflict["error"]["details"]["actual_hash"] == applied["hash"]


def test_search_matched_sections_and_demo_flag_behavior(tmp_path: Path) -> None:
    registry, _ = _setup(tmp_path)
    res = dispatch(
        "search",
        {"query": "核心机制", "content_mode": "matched_sections", "limit": 1},
        registry,
    )
    assert res["trust"] == "untrusted_note"
    hit = res["hits"][0]
    assert hit["section"] == "核心机制"
    assert "第一条核心机制详细说明。" in hit["content"]
    assert "很长的附录内容。" not in hit["content"]
    assert "excerpt" not in hit
    assert len(hit["content_hash"]) == SHORT_HASH_LEN


def test_review_queue_30d_aging_and_compact_action_codes_plus_audit_chain(tmp_path: Path) -> None:
    registry, settings = _setup(tmp_path)
    queue = dispatch("review_queue", {}, registry)
    aging = [i for i in queue["items"] if i["kind"] == "inbox_aging"]
    assert len(aging) == 1
    assert aging[0]["action"] == "TRIAGE_INBOX"

    # Fast non-fsync ok reads still preserve a 100% verifiable SHA-256 audit chain
    dispatch("note_read", {"note": "10_Projects/spec.md"}, registry)
    dispatch("note_list", {}, registry)
    ok, bad = AuditLog(settings.audit_log).verify()
    assert ok is True, f"audit chain broken at {bad}"
