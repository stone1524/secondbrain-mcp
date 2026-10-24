"""Targeted tests for security-core branches the main suites leave dark.

Each function here pins one cluster of uncovered defensive branches found by
pytest-cov: the failure-cleanup path of atomic writes, the lock race losers,
the audit log's garbage-tail recovery and cross-process contention deadline,
and the restore side door's replay/rewrite refusals. They assert existing
behavior only.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from secondbrain_mcp.adapters.mcp_stdio import build_registry, dispatch
from secondbrain_mcp.core import audit as audit_module
from secondbrain_mcp.core.atomic import write_atomic
from secondbrain_mcp.core.audit import AuditLog
from secondbrain_mcp.core.config import Settings
from secondbrain_mcp.core.locking import FileLock, LockConflictError


def make_archive_settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    (vault / "98_Archive").mkdir(parents=True)
    (vault / "00_Inbox/Web").mkdir(parents=True)
    state = tmp_path / "state"
    return Settings(
        vault_root=vault.resolve(),
        state_root=state,
        agent_label="test",
        rag_db=state / "index.db",
        audit_log=state / "logs" / "gateway-audit.jsonl",
        lock_dir=state / "locks",
    )


# ---------- atomic: failure cleanup ----------


def test_write_atomic_failure_cleans_the_temp_and_never_touches_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write that dies mid-flight must leave the previous content intact and
    no temporary file behind — a stray .tmp is a partial copy of the note."""
    target = tmp_path / "notes" / "a.md"
    target.parent.mkdir(parents=True)
    target.write_text("OLD", encoding="utf-8")

    def replace_fails(src, dst):
        raise OSError("disk full mid-replace")

    monkeypatch.setattr(os, "replace", replace_fails)
    with pytest.raises(OSError, match="disk full"):
        write_atomic(target, "NEW")
    monkeypatch.undo()
    assert target.read_text(encoding="utf-8") == "OLD"
    assert list(target.parent.glob("*.tmp")) == [], "the temp file must be unlinked"

    # The cleanup itself can lose the file (another reaper unlinked it first);
    # that must not mask the original error.
    def replace_unlinks_then_fails(src, dst):
        Path(src).unlink()
        raise OSError("disk full mid-replace")

    monkeypatch.setattr(os, "replace", replace_unlinks_then_fails)
    with pytest.raises(OSError, match="disk full"):
        write_atomic(target, "NEW")
    monkeypatch.undo()
    assert target.read_text(encoding="utf-8") == "OLD"
    assert list(target.parent.glob("*.tmp")) == []


# ---------- locking: race losers and unowned releases ----------


def test_lock_race_losers_and_unowned_releases_are_noops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every branch where mutual exclusion must degrade to a no-op: releasing
    a lock never acquired, releasing one whose payload is unparseable, losing
    the stale-rotation race, and losing the release-rename race."""
    locks = tmp_path / "locks"

    # release() without acquire(): nothing owned, nothing to retire.
    dormant = FileLock(locks, tmp_path / "a.md")
    dormant.release()
    assert not dormant.lock_path.exists()

    # A corrupt lock payload must not crash release(); the file stays on disk.
    holder = FileLock(locks, tmp_path / "b.md").acquire()
    holder.lock_path.write_text("{not json", encoding="utf-8")
    holder.release()
    assert holder.lock_path.exists(), "an unparseable lock is evidence, not litter"

    # The stale-rotation loser: the rename succeeded, then a second contender
    # hit FileNotFoundError on the already-moved source. Acquisition continues.
    racer = FileLock(locks, tmp_path / "c.md", stale_after_seconds=0)
    racer.lock_path.write_text("{}", encoding="utf-8")
    os.utime(racer.lock_path, (0, 0))
    original_rename = Path.rename

    def rename_then_lose(self, target):
        original_rename(self, target)
        raise FileNotFoundError("rotated by the other contender first")

    monkeypatch.setattr(Path, "rename", rename_then_lose)
    racer.acquire()  # must not raise despite the lost race
    monkeypatch.setattr(Path, "rename", original_rename)
    assert list((locks / "history").glob("*-stale-*.lock")), "the rotation is preserved"
    racer.release()

    # The release-rename loser: our token matches, but the rename fails.
    contended = FileLock(locks, tmp_path / "d.md").acquire()

    def rename_loses(self, target):
        raise FileNotFoundError("reaped by another contender")

    monkeypatch.setattr(Path, "rename", rename_loses)
    contended.release()  # must swallow the race and clear ownership
    monkeypatch.setattr(Path, "rename", original_rename)
    assert contended.lock_path.exists()
    # ownership was cleared: a second release is a no-op, not a second rename
    contended.release()


# ---------- audit: torn or garbage logs ----------


def test_audit_tail_scan_and_verify_survive_garbage_and_torn_logs(tmp_path: Path) -> None:
    """The hash chain's recovery paths: an empty log chains from genesis, a
    garbage tail wider than the read window is skipped by widening the window,
    verify() tolerates blank lines, refuses an unparseable line, and a missing
    log verifies clean."""
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert AuditLog(empty)._read_last_hash() == AuditLog.GENESIS

    log_path = tmp_path / "audit.jsonl"
    log = AuditLog(log_path, agent_label="torn")
    log.record("note_append", "a.md", phase="outcome", ok=True)
    good = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write("garbage not json\n" * 600)  # far wider than the 4096 window
    reopened = AuditLog(log_path)
    assert reopened._read_last_hash() == good["hash"], (
        "the scan must widen past an unparseable tail and find the last record"
    )

    # verify(): a log that does not exist yet is a valid empty chain
    assert AuditLog(tmp_path / "missing.jsonl").verify() == (True, None)

    # verify(): blank lines are skipped, the chain itself still checks out
    lines = log_path.read_text(encoding="utf-8").splitlines()
    only_good = tmp_path / "blanks.jsonl"
    only_good.write_text("\n".join(["", lines[0], "", ""]), encoding="utf-8")
    assert AuditLog(only_good).verify() == (True, None)

    # verify(): an unparseable line is a broken chain, named as such
    unparseable = tmp_path / "unparseable.jsonl"
    unparseable.write_text(lines[0] + "\nNOT JSON\n", encoding="utf-8")
    assert AuditLog(unparseable).verify() == (False, "unparseable")


# ---------- audit: cross-process contention ----------


def test_audit_append_gives_up_after_sustained_cross_process_contention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wedged append lock must surface as LockConflictError after bounded
    retries — not hang the mutation forever — and must not have appended
    anything; once contention clears, the same call chains correctly."""
    monkeypatch.setattr(audit_module, "_APPEND_RETRY_SECONDS", 0.05)
    log_path = tmp_path / "audit.jsonl"
    log = AuditLog(log_path, agent_label="wedge")
    blocker = FileLock(
        log_path.parent, log_path, relative_name="audit-append", stale_after_seconds=9999
    ).acquire()
    try:
        with pytest.raises(LockConflictError):
            log.record("note_append", "a.md", phase="outcome", ok=True)
        assert not log_path.exists(), "a wedged writer must not have appended anything"
    finally:
        blocker.release()

    log.record("note_append", "a.md", phase="outcome", ok=True)
    ok, bad = AuditLog(log_path).verify()
    assert ok is True, bad
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 1


# ---------- archive: the restore side door ----------


def test_restore_rejects_replays_rewrites_and_pathlike_batch_ids(tmp_path: Path) -> None:
    """Every untested refusal on the restore path: identifier-shaped batch_ids,
    empty manifest states, and crafted manifest entries that replay an already
    restored note, rewrite the archive in place, restore tampered content, or
    clobber an occupied original path."""
    registry, settings = build_registry(make_archive_settings(tmp_path))
    manifests = settings.vault_root / "98_Archive" / ".manifests"

    # no manifests at all
    payload = dispatch("restore", {"batch_id": "latest"}, registry)
    assert payload["isError"] is True
    assert payload["error"]["code"] == "INVALID_ARGUMENTS"

    # the manifest directory exists but holds no batches
    manifests.mkdir(parents=True)
    payload = dispatch("restore", {"batch_id": "latest"}, registry)
    assert payload["isError"] is True

    # batch_id is an identifier, not a path: nothing that could escape
    for hostile in ("../evil", "sub/dir", "..\\evil", ".."):
        payload = dispatch("restore", {"batch_id": hostile}, registry)
        assert payload["isError"] is True
        assert "plain identifier" in payload["error"]["message"]

    payload = dispatch("restore", {"batch_id": "ghost"}, registry)
    assert payload["isError"] is True
    assert "Batch not found" in payload["error"]["message"]

    # a crafted manifest: each entry is a distinct replay/rewrite attack
    review = settings.vault_root / "98_Archive" / "Review" / "manual"
    review.mkdir(parents=True, exist_ok=True)
    archived_hash = hashlib.sha256(b"ARCHIVED").hexdigest()
    (review / "replayed.md").write_text("ARCHIVED", encoding="utf-8")
    (review / "tampered.md").write_text("TAMPERED", encoding="utf-8")
    (review / "occupied.md").write_text("ARCHIVED", encoding="utf-8")
    (review / "clean.md").write_text("CLEAN", encoding="utf-8")
    live = settings.vault_root / "00_Inbox" / "Web" / "occupied.md"
    live.write_text("LIVE", encoding="utf-8")
    (manifests / "batch-crafted.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "batch_id": "batch-crafted",
                "entries": [
                    # rewrite inside the archive: "restore" that never leaves
                    {
                        "from": "98_Archive/Review/inside.md",
                        "to": "98_Archive/Review/moved.md",
                        "hash": "x",
                    },
                    # replay: the manifest's own restores[] already names it
                    {
                        "from": "00_Inbox/Web/replayed.md",
                        "to": "98_Archive/Review/manual/replayed.md",
                        "hash": archived_hash,
                    },
                    # tampered: the archived bytes changed after archiving
                    {
                        "from": "00_Inbox/Web/tampered.md",
                        "to": "98_Archive/Review/manual/tampered.md",
                        "hash": "0" * 64,
                    },
                    # occupied: the original path is live again
                    {
                        "from": "00_Inbox/Web/occupied.md",
                        "to": "98_Archive/Review/manual/occupied.md",
                        "hash": archived_hash,
                    },
                    # clean: passes every check, so dry_run can plan it
                    {
                        "from": "00_Inbox/Web/clean.md",
                        "to": "98_Archive/Review/manual/clean.md",
                        "hash": hashlib.sha256(b"CLEAN").hexdigest(),
                    },
                ],
                "restores": [
                    {"at": "2026-01-01T00:00:00Z", "count": 1, "notes": ["00_Inbox/Web/replayed.md"]}
                ],
            }
        ),
        encoding="utf-8",
    )

    # an `only` filter that matches nothing processes nothing
    payload = dispatch("restore", {"batch_id": "batch-crafted", "only": "zzz-no-match"}, registry)
    assert payload["restored"] == 0
    assert payload["results"] == []

    # dry run: the one clean entry plans, everything else is refused or skipped
    payload = dispatch("restore", {"batch_id": "batch-crafted", "dry_run": True}, registry)
    statuses = {item["note"]: item["status"] for item in payload["results"]}
    assert statuses == {
        "98_Archive/Review/inside.md": "rejected",
        "00_Inbox/Web/replayed.md": "skipped",
        "00_Inbox/Web/tampered.md": "skipped",
        "00_Inbox/Web/occupied.md": "skipped",
        "00_Inbox/Web/clean.md": "would_restore",
    }
    assert (review / "clean.md").exists(), "dry run must not move anything"

    # the real run: identical refusals, plus the one legitimate restore
    payload = dispatch("restore", {"batch_id": "batch-crafted", "dry_run": False}, registry)
    results = {item["note"]: item for item in payload["results"]}
    assert results["98_Archive/Review/inside.md"]["status"] == "rejected"
    assert "inside the archive" in results["98_Archive/Review/inside.md"]["reason"]
    assert results["00_Inbox/Web/replayed.md"]["reason"] == "already restored"
    assert results["00_Inbox/Web/tampered.md"]["reason"] == "archived content changed after archiving"
    assert results["00_Inbox/Web/occupied.md"]["reason"] == "original path occupied"
    assert results["00_Inbox/Web/clean.md"]["status"] == "restored"
    assert payload["restored"] == 1
    assert (settings.vault_root / "00_Inbox/Web/clean.md").read_text(encoding="utf-8") == "CLEAN"
    assert not (review / "clean.md").exists()

    # the live note was never clobbered and the archive was not rewritten
    assert live.read_text(encoding="utf-8") == "LIVE"
    assert not (settings.vault_root / "98_Archive/Review/moved.md").exists()
