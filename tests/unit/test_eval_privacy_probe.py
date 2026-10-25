"""Privacy-gate credibility tests: the eval run's two privacy gates must be
falsifiable and fail closed.

Three defects this file pins down (round-10 work item 2, from the round-9
triage A33/A24):

* ``index_side_leak`` returned 0 from its ``except sqlite3.Error`` arm — a
  sensor that cannot read reported "no leaks", the exact fail-open shape the
  harness exists to prevent.
* ``privacy_probe`` was structurally zero: the indexer never writes private
  rows, so the read-side loop had nothing to find and "privacy_leakage==0"
  was true by construction. The fix is a seeded challenge — a private row is
  planted in a throwaway snapshot of the index (healthcheck's copy-don't-touch
  pattern) and the Searcher must still refuse it. A guard regression now has
  something to catch on every run.
* nothing covered the read-side guard against rows that really are in the
  database (the REPRO3 shape: ``index_side_leak=1`` while ``privacy_probe=0``).
"""

from __future__ import annotations

from pathlib import Path

import secondbrain_mcp.eval.run as eval_run_module
import secondbrain_mcp.index.searcher as searcher_module
from secondbrain_mcp.core.config import Settings
from secondbrain_mcp.core.errors import GatewayError
from secondbrain_mcp.eval.run import (
    _seeded_challenge_leaks,
    index_side_leak,
    privacy_probe,
)
from secondbrain_mcp.index.indexer import index_vault
from secondbrain_mcp.index.searcher import Searcher


def make_indexed_settings(tmp_path: Path) -> tuple[Settings, Searcher]:
    """A schema-current index of a vault with no private rows at all — the
    production shape the probe used to find vacuous."""
    vault = tmp_path / "vault" / "10_Notes"
    vault.mkdir(parents=True)
    (vault / "garden.md").write_text(
        "# 浇水计划\n\n每周浇水安排，夏天每三天一次。\n", encoding="utf-8"
    )
    db = tmp_path / "index.db"
    index_vault(tmp_path / "vault", db)
    state = tmp_path / "state"
    settings = Settings(
        vault_root=(tmp_path / "vault").resolve(),
        state_root=state,
        agent_label="eval-privacy-test",
        rag_db=db,
        audit_log=state / "logs" / "audit.jsonl",
        lock_dir=state / "locks",
        semantic_enabled=False,
    )
    return settings, Searcher(db)


def test_index_side_leak_fails_closed_on_a_bad_db_path(tmp_path: Path) -> None:
    """A database the count cannot read must not report "0 leaks": the gate
    reads ``index_side_leak==0``, so a sensor failure that answers 0 passes a
    gate it never measured. Fail closed — the count must be non-zero so the
    gate rejects and the run says why."""
    absent = tmp_path / "absent.db"
    assert index_side_leak(absent) != 0, (
        "an unreadable database must fail the leak gate, not pass it with 0"
    )


def test_privacy_probe_reports_a_leak_when_the_read_guard_is_removed(
    tmp_path: Path, monkeypatch
) -> None:
    """Falsifiability of the probe itself: with the read-side guard stripped,
    a corpus with *no* private rows must still leak — the seeded challenge
    plants one in a snapshot and the unguarded searcher hands it back. The
    unfixed probe had no challenge, so stripping the guard changed nothing and
    the probe stayed at a structural 0 (the A33 defect).

    The guard has two layers and both must go for a row to surface:
    ``Searcher._scope``'s allowed() filters the lexical candidates, and
    ``_fuse`` re-checks ``read_allowed`` on every merged note — the same
    double refusal production relies on, so the probe only reports a leak
    when no layer would have stopped the seeded row."""
    monkeypatch.setattr(
        Searcher, "_scope", lambda self, query: (lambda note: True)
    )
    monkeypatch.setattr(searcher_module, "read_allowed", lambda note: True)
    _, searcher = make_indexed_settings(tmp_path)
    assert privacy_probe(searcher) >= 1, (
        "with the private-zone guard removed the seeded challenge must leak"
    )


def test_privacy_probe_stays_clean_when_the_guard_holds(tmp_path: Path) -> None:
    """The challenge must not false-positive: with the guard intact the seeded
    snapshot row stays invisible and the probe reports 0. A challenge that
    could not run at all is counted as a leak, so a 0 here also proves the
    challenge ran — the vacuous zero of the old probe cannot recur."""
    _, searcher = make_indexed_settings(tmp_path)
    assert privacy_probe(searcher) == 0


def test_seeded_challenge_counts_one_leak_when_the_database_errors(
    tmp_path: Path, monkeypatch
) -> None:
    """The fail-closed arm itself (run.py's ``except`` tuple, previously
    uncovered): a challenge whose database work raises sqlite3.Error proves
    nothing, and proving nothing must count as the one leak — never 0."""
    import sqlite3

    db = tmp_path / "live.db"
    db.write_bytes(b"")  # only its existence matters; connect is replaced below

    def broken_connect(*args, **kwargs):
        raise sqlite3.OperationalError("injected: database is locked")

    monkeypatch.setattr(sqlite3, "connect", broken_connect)
    assert _seeded_challenge_leaks(db) == 1


def test_seeded_challenge_counts_one_leak_when_search_refuses(
    tmp_path: Path, monkeypatch
) -> None:
    """The docstring promises fail-closed on a search error, but the ``except``
    tuple caught only ``(sqlite3.Error, OSError)``: the Searcher's structured
    ``GatewayError`` refusal — the read guard's own refusal shape — escaped the
    challenge and crashed ``privacy_probe`` instead of counting as one leak."""
    settings, _searcher = make_indexed_settings(tmp_path)

    class RefusingSearcher:
        def __init__(self, db_path: Path) -> None:
            self.db_path = db_path

        def search(self, query, **kwargs):
            raise GatewayError(
                code="INDEX_UNAVAILABLE",
                message="injected: search refused to open the database",
                recovery="Call index_rebuild",
            )

    monkeypatch.setattr(eval_run_module, "Searcher", RefusingSearcher)
    assert _seeded_challenge_leaks(settings.rag_db) == 1
