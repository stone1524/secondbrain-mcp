"""Eval-harness regression tests: the harness must refuse to destroy the index
it measures, score the vault it was given, and count semantic wins by the
documented definition."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from secondbrain_mcp.core.config import Settings
from secondbrain_mcp.eval.build_cases import NO_SHARED_TERM_PROBES, build
from secondbrain_mcp.eval.run import is_semantic_win, notes_below_semantic_min_tokens
from secondbrain_mcp.eval.run import main as eval_main
from secondbrain_mcp.eval.shadow import main as shadow_main
from secondbrain_mcp.index.indexer import index_vault
from secondbrain_mcp.index.schema import initialize, schema_is_current


def make_settings(tmp_path: Path, rag_db: Path) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    state = tmp_path / "state"
    return Settings(
        vault_root=vault.resolve(),
        state_root=state,
        agent_label="eval-test",
        rag_db=rag_db,
        audit_log=state / "logs" / "audit.jsonl",
        lock_dir=state / "locks",
        semantic_enabled=False,
    )


def stale_database(db_path: Path) -> None:
    """A database stamped at an older schema version, holding a live row —
    exactly what initialize() would DROP."""
    connection = initialize(db_path)
    connection.execute(
        "INSERT INTO documents(path, content_hash, size, mtime, updated_at)"
        " VALUES(?, ?, ?, ?, ?)",
        ("10_Notes/keep.md", "a" * 64, 1, 0.0, "1970-01-01T00:00:00Z"),
    )
    connection.execute(
        "UPDATE meta SET value = '3' WHERE key = 'schema_version'"
    )
    connection.commit()
    connection.close()


def test_schema_is_current_probe_is_read_only(tmp_path: Path) -> None:
    db = tmp_path / "index.db"
    assert schema_is_current(tmp_path / "absent.db") is False

    stale_database(db)
    assert schema_is_current(db) is False

    # The probe must not have initialized (and therefore not wiped) the file.
    connection = sqlite3.connect(db)
    try:
        rows = connection.execute("SELECT COUNT(*) FROM documents").fetchone()
        stamp = connection.execute(
            "SELECT value FROM meta WHERE key = ?", ("schema_version",)
        ).fetchone()
    finally:
        connection.close()
    assert rows[0] == 1, "the probe must never touch the data"
    assert stamp[0] == "3"

    connection = initialize(db)
    connection.close()
    assert schema_is_current(db) is True


def test_is_semantic_win_requires_a_lexical_rank1_miss() -> None:
    """A win is the vector channel changing the rank-1 answer: hybrid ranks an
    expected note first *and* the lexical channel's own #1 was not it. The
    earlier version demanded the whole lexical top-5 miss the note — on a
    9-document corpus the top-5 covers 5/9 of the pool, so the gate read 0
    structurally, the unfalsifiable-gate defect in reverse."""
    # Lexical #1 was already the target: the keyword channel answered it.
    assert is_semantic_win(0, ["target.md"], ["target.md"]) is False
    # Lexical #2–#5 promoted to hybrid #1: the vector channel changed the answer.
    assert is_semantic_win(0, ["noise-a", "noise-b", "target.md"], ["target.md"]) is True
    # Lexical missed entirely and hybrid ranks it first: the pure semantic case.
    assert is_semantic_win(0, ["noise-a", "noise-b"], ["target.md"]) is True
    assert is_semantic_win(0, [], ["target.md"]) is True
    # Not rank-1 under hybrid: no win, whatever lexical did.
    assert is_semantic_win(2, [], ["target.md"]) is False
    assert is_semantic_win(None, ["noise-a"], ["target.md"]) is False


def test_eval_refuses_an_empty_index_instead_of_scoring_zero(tmp_path: Path) -> None:
    """A schema-current database with zero active documents is a bad-run shape,
    not a 0.0 recall: one such run left a committed report whose corpus
    snapshot was sha256(b'')[:16]. The harness must refuse before searching."""
    db = tmp_path / "index.db"
    connection = initialize(db)
    connection.close()
    settings = make_settings(tmp_path, db)
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps([{"id": "c1", "query": "x", "expected": ["10_Notes/keep.md"]}]),
        encoding="utf-8",
    )
    report_path = tmp_path / "report.json"

    rc = eval_main(
        ["--cases", str(cases_path), "--report", str(report_path)], settings=settings
    )

    assert rc == 2, "an empty index is a refusal, not a zero score"
    assert not report_path.exists(), "no report may be produced from a refused run"


def test_by_category_reports_the_full_category_set_with_zeros() -> None:
    """An omitted category is indistinguishable from a passing one at a
    glance; the report must carry every category, empty ones as cases: 0, so
    'never tested' stays visible (the demo vault has no technical cases)."""
    from secondbrain_mcp.eval.run import CATEGORIES, CaseResult, EvalReport

    report = EvalReport(
        cases=[CaseResult("k-0", "keyword", "q", 0, ["a.md"])]
    )
    table = report.by_category()
    assert set(CATEGORIES) <= set(table)
    assert table["keyword"]["cases"] == 1
    for empty in ("technical", "no_shared_term"):
        assert table[empty]["cases"] == 0
        assert table[empty]["recall_at_5"] == 0.0


def test_recall_gate_scopes_to_title_derived_cases() -> None:
    """The zero-overlap probes are designed to be lexically weak; folding them
    into the single aggregate would demand a lexical-only CI run answer
    zero-overlap queries — a gate that can never go green. The gate reads the
    title-derived subset; the probes stay in the headline recall and carry the
    semantic gate instead."""
    from secondbrain_mcp.eval.run import TITLE_DERIVED_CATEGORIES, CaseResult, EvalReport

    report = EvalReport(
        cases=[
            CaseResult("k-0", "keyword", "q", 0, ["a.md"]),
            CaseResult("p-1", "no_shared_term", "q2", None, ["b.md"]),
        ]
    )
    assert report.recall_at(5) == 0.5, "headline recall still counts the probe"
    assert report.recall_at(5, TITLE_DERIVED_CATEGORIES) == 1.0
    assert "no_shared_term" not in TITLE_DERIVED_CATEGORIES


def test_report_flags_notes_the_semantic_gate_can_never_reach(tmp_path: Path) -> None:
    """Notes whose every chunk is under the semantic minimum-token gate are
    unmeasurable by the vector channel — a semantic miss on them is coverage
    loss, not model quality, and must ride along with the report."""
    import sqlite3

    vault = tmp_path / "vault" / "10_Notes"
    vault.mkdir(parents=True)
    # 24 distinct terms: tokenize deduplicates, and token_count counts the
    # deduplicated set, so variety — not repetition — clears the gate.
    distinct_terms = " ".join(f"topic{n}" for n in range(24))
    (vault / "tall.md").write_text(
        f"# Tall\n\n{distinct_terms}\n", encoding="utf-8"
    )
    # A short note: every chunk below Searcher's default semantic_min_tokens=20.
    (vault / "short.md").write_text("# 短记\n\n短正文。\n", encoding="utf-8")
    db = tmp_path / "index.db"
    index_vault(vault.parent, db)
    # Lexical-only indexing marks documents LEXICAL_ONLY; flip them to
    # EMBEDDED to represent a vault where vectors are owed.
    connection = sqlite3.connect(db)
    try:
        connection.execute("UPDATE documents SET embed_state = 'EMBEDDED'")
        connection.commit()
    finally:
        connection.close()

    blind = notes_below_semantic_min_tokens(db, 20)
    assert "10_Notes/short.md" in blind
    assert "10_Notes/tall.md" not in blind


def test_eval_refuses_a_stale_index_instead_of_wiping_it(tmp_path: Path) -> None:
    db = tmp_path / "index.db"
    stale_database(db)
    settings = make_settings(tmp_path, db)
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps([{"id": "c1", "query": "x", "expected": ["10_Notes/keep.md"]}]),
        encoding="utf-8",
    )
    report_path = tmp_path / "report.json"

    rc = eval_main(
        ["--cases", str(cases_path), "--report", str(report_path)], settings=settings
    )

    assert rc == 2, "a version-mismatched serving index is a refusal, not a wipe"
    connection = sqlite3.connect(db)
    try:
        rows = connection.execute("SELECT COUNT(*) FROM documents").fetchone()
    finally:
        connection.close()
    assert rows[0] == 1, "the harness must never initialize() the live database"
    assert not report_path.exists(), "no report may be produced from a refused run"


def test_shadow_refuses_a_stale_index_instead_of_wiping_it(tmp_path: Path) -> None:
    db = tmp_path / "index.db"
    stale_database(db)
    settings = make_settings(tmp_path, db)
    queries_path = tmp_path / "queries.json"
    queries_path.write_text(json.dumps([{"query": "x"}]), encoding="utf-8")

    rc = shadow_main(["--queries", str(queries_path)], settings=settings)
    assert rc == 2
    connection = sqlite3.connect(db)
    try:
        rows = connection.execute("SELECT COUNT(*) FROM documents").fetchone()
    finally:
        connection.close()
    assert rows[0] == 1


def test_eval_scores_the_index_of_the_settings_it_was_given(tmp_path: Path, monkeypatch) -> None:
    """The CLI resolves --vault into settings; the harness must use those
    settings, not reload its own from the environment (the nightly run scored
    the default vault's index while the cases named another vault's notes)."""
    vault = tmp_path / "vault" / "10_Notes"
    vault.mkdir(parents=True)
    (vault / "garden.md").write_text(
        "# 浇水计划\n\n每周浇水安排，夏天每三天一次。\n", encoding="utf-8"
    )
    db = tmp_path / "index.db"
    index_vault(vault.parent, db)
    settings = make_settings(tmp_path, db)

    # A decoy environment: if the harness reloaded settings, it would score this
    # empty vault's (nonexistent) index and the run would refuse or fail.
    decoy = tmp_path / "decoy-vault"
    decoy.mkdir()
    monkeypatch.setenv("SB_VAULT_ROOT", str(decoy))
    monkeypatch.delenv("SB_RAG_DB", raising=False)

    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps(
            [{"id": "c1", "query": "浇水 安排", "expected": ["10_Notes/garden.md"]}]
        ),
        encoding="utf-8",
    )
    report_path = tmp_path / "report.json"
    rc = eval_main(
        ["--cases", str(cases_path), "--report", str(report_path)], settings=settings
    )
    assert rc == 0
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["recall_at_5"] == 1.0
    # Provenance: a bare score cannot be reproduced, or exposed as a
    # wrong-vault artifact, after the fact.
    assert payload["vault_root"] == str(settings.vault_root)
    import hashlib

    assert payload["cases_digest"] == hashlib.sha256(cases_path.read_bytes()).hexdigest()[:16]


# ---------- build_cases: the zero-overlap probe set ----------

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_VAULT = REPO_ROOT / "demo-vault"
COMMITTED_CASES = REPO_ROOT / "eval" / "cases-dev.json"


@pytest.mark.skipif(
    not DEMO_VAULT.is_dir() or not COMMITTED_CASES.is_file(),
    reason="repo checkout with the demo vault and committed cases required",
)
def test_committed_cases_file_matches_a_fresh_regeneration() -> None:
    """eval/cases-dev.json is derived from the vault and the scope policy. It
    once lagged a policy change (a case kept a `paths` narrowing for a zone
    that had become default scope), so regeneration must reproduce the
    committed file byte for byte — the same check the CI diff step runs."""
    cases = build(DEMO_VAULT)
    expected = json.dumps(cases, ensure_ascii=False, indent=2)
    assert COMMITTED_CASES.read_text(encoding="utf-8") == expected


def test_no_shared_term_probes_share_no_identity_token(tmp_path: Path) -> None:
    """The probe category is the only one that can measure the vector channel;
    a probe that leaks a title/stem/heading token silently degrades into
    another identity match. The build must reject such a probe loudly."""
    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    target = vault / "10_Notes" / "浇水计划.md"
    target.write_text("# 浇水计划\n\n冬季每月浇一次。\n", encoding="utf-8")

    # A clean probe passes and lands in the category.
    cases = build(vault)
    assert [case for case in cases if case["category"] == "no_shared_term"] == []

    leaked = {"10_Notes/浇水计划.md": ("花园多久浇一次水计划",)}
    monkeytable = NO_SHARED_TERM_PROBES
    original = dict(monkeytable)
    try:
        monkeytable.clear()
        monkeytable.update(leaked)
        with pytest.raises(ValueError, match="identity terms"):
            build(vault)
    finally:
        monkeytable.clear()
        monkeytable.update(original)


def test_probes_are_present_for_the_demo_vault() -> None:
    if not DEMO_VAULT.is_dir():  # pragma: no cover - wheel-style checkout
        pytest.skip("demo vault not present")
    cases = build(DEMO_VAULT)
    probes = [case for case in cases if case["category"] == "no_shared_term"]
    assert len(probes) == sum(len(v) for v in NO_SHARED_TERM_PROBES.values())
    # Every probe targets an in-scope note, so no `paths` narrowing is needed.
    assert all("paths" not in case for case in probes)
