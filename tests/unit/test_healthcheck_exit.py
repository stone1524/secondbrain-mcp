"""Health-check regression: the live-serving section must gate the exit code.

The command's stated purpose is to prove the serving index answers; the exit
code used to read only the scratch-vault contract half, so a missing, empty,
or unsearchable live database still exited 0."""

from __future__ import annotations

from secondbrain_mcp.adapters import healthcheck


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
