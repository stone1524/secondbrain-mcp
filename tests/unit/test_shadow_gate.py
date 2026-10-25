"""Shadow-gate credibility tests (round-10 work item 2, triage A15).

``shadow.main`` was entirely untested (shadow.py:117-197, coverage 48%): the
``correctness_passed`` expression could be mutated to a constant True and no
test would notice, and the gate had a fail-open hole — an old side that
*cannot run* (node missing, hub path wrong: the usual CI condition) leaves
every scored row with ``old=[]``, so ``old_correct`` pins at 0 and
``new_correct >= old_correct`` passes vacuously no matter how wrong the new
retriever is. The gate is the P4 switch decision; a comparison that produced
no old-side data must fail it closed.

Both directions are exercised in-process through ``main(argv)`` with the Node
half of the comparison stubbed — the new half runs the real Searcher against a
real index, so the report's counts describe an actual retrieval.
"""

from __future__ import annotations

import json
from pathlib import Path

from secondbrain_mcp.core.config import Settings
from secondbrain_mcp.eval import shadow as shadow_module
from secondbrain_mcp.eval.shadow import main as shadow_main
from secondbrain_mcp.index.indexer import index_vault


def make_settings(tmp_path: Path, rag_db: Path) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    state = tmp_path / "state"
    return Settings(
        vault_root=vault.resolve(),
        state_root=state,
        agent_label="shadow-gate-test",
        rag_db=rag_db,
        audit_log=state / "logs" / "audit.jsonl",
        lock_dir=state / "locks",
        semantic_enabled=False,
    )


def make_index(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault" / "10_Notes"
    vault.mkdir(parents=True)
    (vault / "apple.md").write_text(
        "# Apple\n\napple orchard fruit harvest\n", encoding="utf-8"
    )
    (vault / "banana.md").write_text(
        "# Banana\n\nbanana split dessert\n", encoding="utf-8"
    )
    db = tmp_path / "index.db"
    index_vault(tmp_path / "vault", db)
    return make_settings(tmp_path, db)


def run_shadow(
    monkeypatch, tmp_path: Path, settings: Settings, queries: list[dict], old_answers: dict
) -> tuple[int, dict]:
    """Run shadow.main in-process over one scenario: ``queries`` is the query
    file payload; ``old_answers`` answers the Node half in-process, and a
    query missing from the mapping makes the old side fail to run."""
    queries_path = tmp_path / "queries.json"
    queries_path.write_text(json.dumps(queries), encoding="utf-8")

    def fake_old(text: str, **kwargs) -> list[str]:
        if text not in old_answers:
            raise RuntimeError("node: command not found (hub missing)")
        return old_answers[text]

    monkeypatch.setattr(shadow_module, "run_old", fake_old)
    report_path = tmp_path / "shadow-report.json"
    rc = shadow_main(
        ["--queries", str(queries_path), "--report", str(report_path)],
        settings=settings,
    )
    return rc, json.loads(report_path.read_text(encoding="utf-8"))


def test_old_side_failure_cannot_pass_the_correctness_gate(
    tmp_path: Path, monkeypatch
) -> None:
    """The fail-open hole: an old side that errors on every scored query used
    to leave ``old_correct`` at 0, so the gate passed vacuously — even with a
    fully correct new retriever there was no comparison to point at. Fail
    closed: no old-side data, no pass."""
    settings = make_index(tmp_path)
    rc, report = run_shadow(
        monkeypatch,
        tmp_path,
        settings,
        queries=[{"query": "banana split dessert", "expected": ["10_Notes/banana.md"]}],
        old_answers={},
    )
    assert report["scored_queries"] > 0, "the scenario must actually be scored"
    assert report["new_correct"] == 1, "the new side answers; the old side produced nothing"
    assert report["gate"]["correctness_passed"] is False
    assert report["gate"]["passed"] is False
    assert rc == 1, "an old side that cannot run must fail the gate, not pass it"


def test_gate_rejects_when_old_is_right_and_new_is_wrong(
    tmp_path: Path, monkeypatch
) -> None:
    """Direction 1: the old retriever answers, the new one misses — the gate
    must reject (this is the switch decision the whole harness exists for)."""
    settings = make_index(tmp_path)
    rc, report = run_shadow(
        monkeypatch,
        tmp_path,
        settings,
        queries=[{"query": "qqq_unmatchable", "expected": ["10_Notes/apple.md"]}],
        old_answers={"qqq_unmatchable": ["10_Notes/apple.md"]},
    )
    assert report["scored_queries"] > 0
    assert report["old_correct"] == 1
    assert report["new_correct"] == 0
    assert report["gate"]["overlap_passed"] is False
    assert report["gate"]["correctness_passed"] is False
    assert report["gate"]["passed"] is False
    assert rc == 1


def test_gate_passes_when_new_is_right_and_old_is_wrong(
    tmp_path: Path, monkeypatch
) -> None:
    """Direction 2: the new retriever answers what the old one missed — an
    improvement, exactly what the correctness gate exists to allow through."""
    settings = make_index(tmp_path)
    rc, report = run_shadow(
        monkeypatch,
        tmp_path,
        settings,
        queries=[{"query": "banana split dessert", "expected": ["10_Notes/banana.md"]}],
        old_answers={"banana split dessert": ["10_Notes/gone.md"]},
    )
    assert report["scored_queries"] > 0
    assert report["new_correct"] == 1
    assert report["old_correct"] == 0
    assert report["gate"]["correctness_passed"] is True
    assert report["gate"]["passed"] is True
    assert rc == 0


def test_zero_scored_queries_run_in_agreement_only_mode(
    tmp_path: Path, monkeypatch
) -> None:
    """shadow.py's empty-scored arm, pinned as intentional — the choice this
    work item recorded (a test, not a comment): with no ``expected`` fields
    nothing is scored, correctness is vacuously true, and the gate falls back
    to measuring agreement alone. The report still says ``scored_queries: 0``,
    so the vacuity stays visible to whoever reads the numbers instead of
    masquerading as a correctness verdict."""
    settings = make_index(tmp_path)
    rc, report = run_shadow(
        monkeypatch,
        tmp_path,
        settings,
        queries=[{"query": "banana split dessert"}],
        old_answers={"banana split dessert": ["10_Notes/banana.md"]},
    )
    assert report["scored_queries"] == 0
    assert report["old_correct"] == 0 and report["new_correct"] == 0
    assert report["gate"]["correctness_passed"] is True
    assert report["gate"]["overlap_passed"] is True
    assert report["gate"]["passed"] is True
    assert rc == 0
