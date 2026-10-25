"""Health-check regression: the live-serving section must gate the exit code.

The command's stated purpose is to prove the serving index answers; the exit
code used to read only the scratch-vault contract half, so a missing, empty,
or unsearchable live database still exited 0."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from secondbrain_mcp.adapters import healthcheck
from secondbrain_mcp.core.config import Settings


def test_live_checks_pass_shapes() -> None:
    healthy = {
        "snapshot_available": True,
        "snapshot_schema_current": True,
        "live_documents_indexed": True,
        "live_search_functional": True,
    }
    assert healthcheck.live_checks_pass(healthy) is True

    # A schema-behind snapshot is the documented informational case.
    behind = {"snapshot_available": True, "snapshot_schema_current": False}
    assert healthcheck.live_checks_pass(behind) is True

    # Every failure shape the live probe can produce must fail the check.
    assert healthcheck.live_checks_pass({"snapshot_available": False, "error": "missing"}) is False
    assert healthcheck.live_checks_pass({"error": "config error"}) is False
    assert (
        healthcheck.live_checks_pass(
            {**healthy, "live_documents_indexed": False}
        )
        is False
    )
    assert (
        healthcheck.live_checks_pass(
            {**healthy, "live_search_functional": False}
        )
        is False
    )
    assert healthcheck.live_checks_pass(None) is False
    assert healthcheck.live_checks_pass("unexpected") is False


def test_main_exits_nonzero_when_the_live_probe_cannot_run(monkeypatch, capsys) -> None:
    monkeypatch.setattr(healthcheck, "check_contract", lambda: {"surface": True})
    monkeypatch.setattr(healthcheck, "load_settings", lambda: object())
    monkeypatch.setattr(
        healthcheck,
        "check_live_index",
        lambda settings: {"snapshot_available": False, "error": "no such file"},
    )
    assert healthcheck.main() == 1
    assert '"passed": false' in capsys.readouterr().out


def test_main_exits_nonzero_when_the_live_index_is_empty(monkeypatch, capsys) -> None:
    monkeypatch.setattr(healthcheck, "check_contract", lambda: {"surface": True})
    monkeypatch.setattr(healthcheck, "load_settings", lambda: object())
    monkeypatch.setattr(
        healthcheck,
        "check_live_index",
        lambda settings: {
            "snapshot_available": True,
            "snapshot_schema_current": True,
            "live_documents_indexed": False,
            "live_search_functional": True,
        },
    )
    assert healthcheck.main() == 1


def test_main_exits_zero_when_contract_and_live_are_healthy(monkeypatch, capsys) -> None:
    monkeypatch.setattr(healthcheck, "check_contract", lambda: {"surface": True})
    monkeypatch.setattr(healthcheck, "load_settings", lambda: object())
    monkeypatch.setattr(
        healthcheck,
        "check_live_index",
        lambda settings: {
            "snapshot_available": True,
            "snapshot_schema_current": True,
            "live_documents_indexed": True,
            "live_search_functional": True,
        },
    )
    assert healthcheck.main() == 0
    assert '"passed": true' in capsys.readouterr().out


def test_main_exits_zero_when_the_schema_is_behind_but_the_snapshot_answers(
    monkeypatch, capsys
) -> None:
    """Rebuild-pending stays a warning by the probe's own documented intent:
    the running server is on older code, which is timing, not breakage."""
    monkeypatch.setattr(healthcheck, "check_contract", lambda: {"surface": True})
    monkeypatch.setattr(healthcheck, "load_settings", lambda: object())
    monkeypatch.setattr(
        healthcheck,
        "check_live_index",
        lambda settings: {"snapshot_available": True, "snapshot_schema_current": False},
    )
    assert healthcheck.main() == 0


# --- real-probe cases -------------------------------------------------------
# The four main() cases above stub both probes, so a broken probe body (the
# gate this module exists to be) left the suite green. These run the real
# probe functions end to end, unpatched.


def test_check_contract_runs_green_on_a_real_scratch_vault() -> None:
    """The unpatched probe runs the full tool-boundary contract hermetically
    (scratch vault it creates itself, semantic off): every check it reports
    must come back True."""
    checks = healthcheck.check_contract()
    assert checks, "probe returned no checks at all"
    failed = {name: ok for name, ok in checks.items() if ok is not True}
    assert not failed, f"contract probe failures: {failed}"


def _probe_settings(tmp_path: Path) -> Settings:
    """Temp vault + temp state, mirroring the constructor check_contract uses."""
    return Settings(
        vault_root=(tmp_path / "vault").resolve(),
        state_root=tmp_path / "state",
        agent_label="health-probe-test",
        rag_db=tmp_path / "state" / "index.db",
        audit_log=tmp_path / "state" / "logs" / "gateway-audit.jsonl",
        lock_dir=tmp_path / "state" / "locks",
        semantic_enabled=False,  # hermetic: lexical-only, never loads a model
    )


def test_check_live_index_answers_from_a_real_snapshot(tmp_path) -> None:
    """Unpatched check_live_index on a temp vault+state with a freshly built
    index: the structured return carries the three live checks, all True.

    A writer connection is held open across the probe, the way a serving
    gateway would, so the database still carries live -wal/-shm sidecars and
    the probe's sidecar-copy branch runs against real files."""
    vault = tmp_path / "vault"
    (vault / "00_Inbox/Web").mkdir(parents=True)
    (vault / "00_Inbox/Web/health.md").write_text(
        "# health\n\nbody\n", encoding="utf-8"
    )
    registry, settings = healthcheck.build_registry(_probe_settings(tmp_path))
    rebuilt = healthcheck.dispatch("index_rebuild", {}, registry)
    assert rebuilt.get("isError") is not True and rebuilt.get("indexed", 0) > 0, rebuilt
    keeper = sqlite3.connect(str(settings.rag_db))
    # An idle connection materializes no sidecars; the first read does (see
    # SQLite's WAL behavior), and that read is what a serving gateway is
    # doing all the time.
    keeper.execute("SELECT COUNT(*) FROM documents").fetchone()
    try:
        live = healthcheck.check_live_index(settings)
    finally:
        keeper.close()
    assert live.get("snapshot_schema_current") is True, live
    assert live.get("live_documents_indexed") is True, live
    assert live.get("live_search_functional") is True, live
    assert healthcheck.live_checks_pass(live) is True


def test_check_live_index_missing_database_reports_snapshot_unavailable(tmp_path) -> None:
    """No database file at all: the probe must report that in its structured
    failure shape instead of raising, and the exit gate must count it as a
    failure (that is the case the module exists to catch)."""
    live = healthcheck.check_live_index(_probe_settings(tmp_path))
    assert live.get("snapshot_available") is False, live
    assert live.get("error"), live
    assert healthcheck.live_checks_pass(live) is False


def test_check_live_index_database_without_meta_is_informational(tmp_path) -> None:
    """A snapshot with no meta table (pre-schema or empty database) is probed
    as-is: schema-current goes False, and the gate keeps treating it as a
    rebuild-pending warning, not a failure."""
    settings = _probe_settings(tmp_path)
    settings.state_root.mkdir(parents=True, exist_ok=True)
    sqlite3.connect(str(settings.rag_db)).close()  # bare database, zero tables
    live = healthcheck.check_live_index(settings)
    assert live == {"snapshot_schema_current": False}, live
    assert healthcheck.live_checks_pass(live) is True
