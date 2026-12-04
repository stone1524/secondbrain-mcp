"""P3 tests: single-source Python cleanup service & CLI cleanup/context commands."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from secondbrain_mcp.adapters.cli import main as cli_main
from secondbrain_mcp.core.audit import AuditLog
from secondbrain_mcp.services.archive import ArchiveService
from secondbrain_mcp.services.cleanup import detect_cleanup_candidates, run_auto_archive


def _seed_vault(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    for rel in (
        "00_Inbox/Web",
        "10_Projects",
        "30_Resources/FileIndex",
        "40_Persona/Preferences",
        "95_Private",
        "98_Archive",
    ):
        (vault / rel).mkdir(parents=True, exist_ok=True)
    # Exact duplicates
    (vault / "10_Projects/dup-a.md").write_text("# 重复文档\n\n完全相同正文。\n", encoding="utf-8")
    (vault / "10_Projects/dup-b.md").write_text("# 重复文档\n\n完全相同正文。\n", encoding="utf-8")
    # Orphan index pointing to nonexistent file
    (vault / "30_Resources/FileIndex/orphan.md").write_text(
        "---\ntype: file-index\nfile_path: Z:/no/such/file.pdf\n---\n\n# orphan\n",
        encoding="utf-8",
    )
    # 35-day aged inbox note (> 30d unified threshold)
    aged_note = vault / "00_Inbox/Web/stale.md"
    aged_note.write_text("---\nstatus: inbox\n---\n\n# 过期收集\n\n正文。\n", encoding="utf-8")
    old_ts = time.time() - 35 * 86400
    os.utime(aged_note, (old_ts, old_ts))
    # Private duplicate MUST be completely ignored
    (vault / "95_Private/dup-priv.md").write_text("# 重复文档\n\n完全相同正文。\n", encoding="utf-8")
    return vault


def test_cleanup_service_detects_and_atomically_archives_objective_only(tmp_path: Path) -> None:
    vault = _seed_vault(tmp_path)
    state = tmp_path / "state"
    state.mkdir()

    scan = detect_cleanup_candidates(vault)
    by_cat = {c["category"]: c["note"] for c in scan["candidates"]}
    assert by_cat["exact_duplicate"] == "10_Projects/dup-b.md"
    assert by_cat["orphan_index"] == "30_Resources/FileIndex/orphan.md"
    assert by_cat["inbox_aging"] == "00_Inbox/Web/stale.md"
    assert all("95_Private" not in c["note"] for c in scan["candidates"])

    archiver = ArchiveService(
        root=vault,
        audit=AuditLog(state / "audit.jsonl", agent_label="cleanup-test"),
        lock_dir=state / "locks",
    )
    # Dry-run moves nothing
    plan = run_auto_archive(vault, archiver, dry_run=True)
    assert plan["dry_run"] is True
    assert plan["objective_total"] == 2
    assert plan["archived"] == 0
    assert (vault / "10_Projects/dup-b.md").exists()

    # Apply moves objective items into 98_Archive/Auto with atomic rollback manifest
    done = run_auto_archive(vault, archiver, dry_run=False)
    assert done["archived"] == 2
    assert done["batch_id"]
    assert not (vault / "10_Projects/dup-b.md").exists()
    assert not (vault / "30_Resources/FileIndex/orphan.md").exists()
    assert (vault / "00_Inbox/Web/stale.md").exists(), "judgment category must stay"

    # Residual candidates written to 90_Agent/review/cleanup-candidates-latest.json
    latest = json.loads(
        (vault / "90_Agent/review/cleanup-candidates-latest.json").read_text(encoding="utf-8")
    )
    assert [c["category"] for c in latest["candidates"]] == ["inbox_aging"]

    # Manifest is complete and restorable via ArchiveService
    manifest = json.loads(
        (vault / "98_Archive/.manifests" / f"{done['batch_id']}.json").read_text(encoding="utf-8")
    )
    assert manifest["state"] == "complete"
    assert len(manifest["entries"]) == 2
    restored = archiver.restore(done["batch_id"], dry_run=False)
    assert restored["restored"] == 2
    assert (vault / "10_Projects/dup-b.md").exists()


def test_cli_cleanup_and_context_commands(tmp_path: Path, monkeypatch, capsys) -> None:
    vault = _seed_vault(tmp_path)
    state = tmp_path / "state"
    monkeypatch.setenv("SB_VAULT_ROOT", str(vault))
    monkeypatch.setenv("SB_STATE_ROOT", str(state))
    monkeypatch.setenv("SB_RAG_SEMANTIC", "0")

    rc_ctx = cli_main(["context"])
    assert rc_ctx == 0
    ctx_out = json.loads(capsys.readouterr().out)
    assert "etag" in ctx_out and "catalog" in ctx_out

    rc_clean = cli_main(["cleanup", "--apply"])
    assert rc_clean == 0
    clean_out = json.loads(capsys.readouterr().out)
    assert clean_out["archived"] == 2
    # Dirty markers dropped for moved paths
    assert (state / "index-dirty-paths").exists()
