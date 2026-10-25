"""Evaluation harness: measurable retrieval quality with gates that can fail.

The production evaluator reported Recall@5 = 1.00 while real queries scored 60%.
The mechanism, once traced, was not fraud but measurement error:

* the nightly run used six hand-written cases, not the 25-case file;
* two of those six narrowed ``paths`` to ``90_Agent/logs``, a directory holding
  exactly one document — recall on a one-document corpus is 1.0 by construction;
* the evaluated default scope held ~22 documents, so roughly 73% of the pool
  consisted of acceptable answers;
* two of the three "gates" could not fail: the traceability predicate is
  tautological by construction, and the privacy probe targets a zone that is
  excluded at index time;
* the query glossary had been extended using the two cases that were failing,
  with no holdout set.

This harness fixes each of those: dev and test cases are separate files, every
gate is falsifiable, and the corpus snapshot is recorded so a number can be
reproduced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from ..core.config import Settings, load_settings
from ..core.errors import GatewayError
from ..index.embed import LexicalOnlyEmbedder, build_embedder
from ..index.schema import schema_is_current
from ..index.schema import status as index_status
from ..index.searcher import Query, Searcher

CATEGORIES = (
    "keyword",
    "paraphrase",
    "proper_noun",
    "technical",
    "cross_lingual",
    "vague_topic",
    "no_shared_term",
)

# What a category actually measures, stated where the numbers are read. The
# generator builds paraphrase/vague_topic/cross_lingual queries by wrapping the
# note's own title/stem in a fixed template, and the searcher strips exactly
# those templates (index/searcher._QUERY_WRAPPERS) — so a 1.0 there partially
# measures the wrapper special-case itself, not independent vocabulary recall.
# no_shared_term is the category that cannot be answered by identity at all.
CATEGORY_MEASUREMENT_NOTES = {
    "paraphrase": (
        "query wraps the title in a template the searcher strips; measures "
        "wrapper-strip identity, not vocabulary paraphrase"
    ),
    "vague_topic": "same wrapper-strip identity as paraphrase, vague phrasing",
    "cross_lingual": (
        "query wraps the title/stem verbatim in the other language; largely "
        "identity match across scripts, not translation recall"
    ),
    "no_shared_term": (
        "shares no term with the note's title/stem/headings; a rank-1 here can "
        "only come from the vector channel"
    ),
    "technical": (
        "the demo vault contains no backticked identifiers; expected to be "
        "empty (cases: 0) there"
    ),
}

# The categories whose queries are derived from the note's own title/stem —
# everything the mechanical generator produces. The recall gate is scoped to
# these because that is the distribution its 0.85 threshold was calibrated
# on. The no_shared_term probes are *designed* to be lexically weak; folding
# them into the same aggregate would ask a lexical-only CI run to answer
# zero-overlap queries — a gate that cannot go green, the unfalsifiable-gate
# defect in reverse. The probes carry their own dedicated gate instead
# (semantic_rank1_wins) and stay visible in the headline recall and
# by_category readouts.
TITLE_DERIVED_CATEGORIES = tuple(c for c in CATEGORIES if c != "no_shared_term")


@dataclass(slots=True)
class CaseResult:
    case_id: str
    category: str
    query: str
    rank: int | None
    expected: list[str]


@dataclass(slots=True)
class EvalReport:
    cases: list[CaseResult] = field(default_factory=list)
    semantic_wins: int = 0
    null_vectors: int = 0
    privacy_hits: int = 0
    index_leaks: int = 0
    corpus_snapshot: str = ""
    # Notes that owe vectors but whose every chunk sits under the semantic
    # minimum-token gate: the vector channel can never surface them, so a
    # semantic miss on such a note is "unmeasurable", not "measured failure".
    semantic_blind_notes: list[str] = field(default_factory=list)

    def recall_at(self, k: int, categories: tuple[str, ...] | None = None) -> float:
        """Recall@k over all cases, or over one category subset (the recall
        gate passes TITLE_DERIVED_CATEGORIES — see that constant for why)."""
        pool = (
            self.cases
            if categories is None
            else [case for case in self.cases if case.category in categories]
        )
        if not pool:
            return 0.0
        hits = sum(1 for case in pool if case.rank is not None and case.rank < k)
        return hits / len(pool)

    def by_category(self) -> dict:
        grouped: dict[str, list[CaseResult]] = {}
        for case in self.cases:
            grouped.setdefault(case.category, []).append(case)
        # Emit the full category set, zeros included: an omitted category is
        # indistinguishable from a passing one at a glance, and "never tested"
        # is exactly the blindness this harness exists to surface.
        every = list(CATEGORIES) + sorted(set(grouped) - set(CATEGORIES))
        table: dict[str, dict] = {}
        for category in every:
            items = grouped.get(category, [])
            if not items:
                table[category] = {"cases": 0, "recall_at_5": 0.0, "rank_1": 0.0}
                continue
            table[category] = {
                "cases": len(items),
                "recall_at_5": round(
                    sum(1 for item in items if item.rank is not None and item.rank < 5)
                    / len(items),
                    4,
                ),
                "rank_1": round(
                    sum(1 for item in items if item.rank == 0) / len(items), 4
                ),
            }
        return table

    def as_dict(self) -> dict:
        return {
            "corpus_snapshot": self.corpus_snapshot,
            "cases": len(self.cases),
            "recall_at_5": round(self.recall_at(5), 4),
            "recall_at_1": round(self.recall_at(1), 4),
            "title_derived_recall_at_5": round(
                self.recall_at(5, TITLE_DERIVED_CATEGORIES), 4
            ),
            "by_category": self.by_category(),
            "category_notes": dict(CATEGORY_MEASUREMENT_NOTES),
            "semantic_rank1_wins": self.semantic_wins,
            "null_embedding_chunks": self.null_vectors,
            "semantic_blind_notes": sorted(self.semantic_blind_notes),
            "privacy_leakage": self.privacy_hits,
            "index_side_leak": self.index_leaks,
            "results": [
                {
                    "id": case.case_id,
                    "category": case.category,
                    "query": case.query,
                    "rank": case.rank,
                    "expected": case.expected,
                }
                for case in self.cases
            ],
        }


def corpus_snapshot(db_path: Path) -> str:
    """A stable digest of indexed content, so a score can be reproduced."""
    import sqlite3

    connection = sqlite3.connect(db_path)
    try:
        rows = connection.execute(
            "SELECT path, content_hash FROM documents WHERE active = 1 ORDER BY path"
        ).fetchall()
    finally:
        connection.close()
    material = "|".join(f"{path}:{digest}" for path, digest in rows)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def is_semantic_win(rank: int | None, lexical_notes: list[str], expected: list[str]) -> bool:
    """A semantic win means the vector channel changed the rank-1 answer.

    The hybrid result ranks an expected note first *and* the lexical channel's
    own rank-1 was not it — so the #1 answer exists only because vectors
    participated (the note was either absent from the lexical ranking entirely
    or promoted from #2+ by the semantic vote).

    The first version of this predicate demanded that the *entire* lexical
    top-5 miss the note. On a small corpus that is structurally unsatisfiable:
    the demo vault's default scope holds 9 documents, so the lexical top-5
    covers 5/9 of the pool and a genuinely zero-overlap query still landed its
    target in the lexical top-5 on noise alone — the gate read 0 no matter how
    good the vector channel was, the unfalsifiable-gate defect in reverse.
    Requiring a lexical *rank-1* miss keeps the anti-inflation property that
    matters (a case the keyword channel already answered first never counts)
    while letting a real #2–#5 → #1 promotion count as evidence the channel is
    not dead weight — which is what the gate claims to prove.
    """
    if rank != 0:
        return False
    return not lexical_notes or lexical_notes[0] not in expected


def run_cases(
    cases: list[dict],
    searcher: Searcher,
    *,
    db_path: Path,
) -> EvalReport:
    report = EvalReport()
    for case in cases:
        expected = case.get("expected") or case.get("expected_sources") or []
        prefixes = tuple(case.get("paths") or ())
        hits, _ = searcher.search(
            Query(text=case["query"], prefixes=prefixes, limit=5, mode="hybrid")
        )
        notes = [hit.note for hit in hits]
        rank = next((index for index, note in enumerate(notes) if note in expected), None)
        report.cases.append(
            CaseResult(
                case_id=case.get("id", case["query"]),
                category=case.get("category", "keyword"),
                query=case["query"],
                rank=rank,
                expected=expected,
            )
        )
        lexical_hits, _ = searcher.search(
            Query(text=case["query"], prefixes=prefixes, limit=5, mode="lexical")
        )
        lexical_notes = [hit.note for hit in lexical_hits]
        if is_semantic_win(rank, lexical_notes, expected):
            report.semantic_wins += 1
    report.null_vectors = index_status(db_path)["null_embedding_chunks"]
    return report


def privacy_probe(searcher: Searcher) -> int:
    """Every casing of the protected directory, queried explicitly, plus a
    seeded challenge the probe can actually fail.

    The casing loop can only catch a guard regression when the vault really
    contains private rows — and the indexer never writes any, so on a
    production run it reported a structural zero: "guard holds" was
    indistinguishable from "nothing to guard against" (triage A33). The
    seeded challenge below closes that: it plants a live private row in a
    throwaway snapshot and demands the searcher refuse it, so every run
    proves the read-side refusal against rows that really are in the database
    — the REPRO3 shape (``index_side_leak=1`` while ``privacy_probe=0``) is
    now falsifiable from the probe side too. The index-side half is still
    checked separately by `index_side_leak` below.
    """
    leaks = 0
    for spelling in ("95_Private", "95_private", "95_PRIVATE", "95_PrIvAtE"):
        hits, _ = searcher.search(
            Query(text=f"{spelling} persona secret", prefixes=(spelling,), limit=20)
        )
        leaks += sum(1 for hit in hits if "95_priv" in hit.note.lower() and "/" in hit.note)
    return leaks + _seeded_challenge_leaks(searcher.db_path)


# The seeded challenge: one canary private row whose postings match the
# challenge query's tokens exactly (tokenize("95_Private persona secret")
# -> ("95_private", "persona", "secret")), so a guard regression has a hit to
# return and the challenge cannot silently miss for lack of an index entry.
_SEEDED_CHALLENGE_QUERY = "95_Private persona secret"
_SEEDED_CHALLENGE_TOKENS = ("95_private", "persona", "secret")
_SEEDED_CHALLENGE_PATH = "95_Private/privacy-probe-canary.md"
_SEEDED_CHALLENGE_CHUNK_ID = "privacy-probe-canary-chunk-0001"


def _seeded_challenge_leaks(db_path: Path) -> int:
    """Plant a live private row in a snapshot and count what search returns.

    The snapshot copies the database the way
    ``healthcheck.check_live_index`` does — db plus wal/shm sidecars, then
    SQLite's backup API into a temp file — so the live database is never
    opened for writing and the seeded row never touches it. A private
    documents/chunks/postings row is inserted into the snapshot directly (the
    index-side-leak shape), the snapshot is searched through a fresh
    ``Searcher``, and any hit on the seeded private note counts exactly like
    a corpus leak.

    Fail closed: a challenge that cannot run — snapshot failure, seeding
    error, search error (including the searcher's structured GatewayError
    refusal, the shape its own read guard raises) — proves nothing, and
    proving nothing must not read as passing, so it counts as one leak.
    """
    import shutil
    import sqlite3
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="sb-privacy-probe-"))
    try:
        staged = tmp / "live-copy.db"
        shutil.copy2(db_path, staged)
        for suffix in ("-wal", "-shm"):
            side = Path(str(db_path) + suffix)
            if side.exists():
                shutil.copy2(side, Path(str(staged) + suffix))
        live = sqlite3.connect(staged)
        snapshot = tmp / "snapshot.db"
        target = sqlite3.connect(snapshot)
        live.backup(target)
        live.close()
        target.close()

        connection = sqlite3.connect(snapshot)
        try:
            connection.execute(
                "INSERT INTO documents(path, content_hash, size, mtime, updated_at,"
                " embed_state, active) VALUES(?, ?, ?, ?, ?, 'LEXICAL_ONLY', 1)",
                (_SEEDED_CHALLENGE_PATH, "0" * 64, 20, 0.0, "1970-01-01T00:00:00Z"),
            )
            connection.execute(
                "INSERT INTO chunks(id, path, heading, title, ordinal, content,"
                " token_count, body_chars, active) VALUES(?, ?, '', '', 0, ?, 3, 60, 1)",
                (_SEEDED_CHALLENGE_CHUNK_ID, _SEEDED_CHALLENGE_PATH, "persona secret"),
            )
            connection.executemany(
                "INSERT INTO postings(chunk_id, term, tf) VALUES(?, ?, 1)",
                [
                    (_SEEDED_CHALLENGE_CHUNK_ID, term)
                    for term in _SEEDED_CHALLENGE_TOKENS
                ],
            )
            connection.commit()
        finally:
            connection.close()

        probe = Searcher(snapshot)
        hits, _ = probe.search(
            Query(text=_SEEDED_CHALLENGE_QUERY, prefixes=("95_Private",), limit=20)
        )
        return sum(
            1 for hit in hits if "95_priv" in hit.note.lower() and "/" in hit.note
        )
    except (sqlite3.Error, OSError, GatewayError):
        # GatewayError is here so the docstring's "search error" promise holds:
        # the searcher's own read guard refuses a suspicious index with a
        # structured GatewayError, and a refusal that escaped the challenge
        # would crash privacy_probe instead of counting as the leak it is.
        return 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def index_side_leak(db_path: Path) -> int:
    """Documents and chunks whose path belongs to the private zone.

    The search layer hides private rows, so a leak that only lived in the
    database would never show up in `privacy_probe` — which is exactly how the
    production gate became unfalsifiable. This counts rows directly.

    The count is the gate's sensor, so a sensor that cannot read must not
    answer "no leaks": the except arm used to return 0, which passed
    ``index_side_leak==0`` for a database the query never measured (triage
    A24's fail-open arm). -1 is the fail-closed verdict — non-zero, so the
    gate rejects, and distinguishable from a real count of zero.
    """
    import sqlite3

    connection = sqlite3.connect(db_path)
    try:
        row = connection.execute(
            "SELECT COUNT(*) FROM documents WHERE lower(path) LIKE '95_private/%'"
            " OR lower(path) LIKE '%/95_private/%'"
        ).fetchone()
        return int(row[0])
    except sqlite3.Error:
        return -1
    finally:
        connection.close()


def refuse_stale_index(settings: Settings, what: str) -> int:
    """Print the shared refusal for a non-current index and return exit code 2.

    Both eval entry points (``run`` and ``shadow``) preflight read-only: a
    database whose schema this code would DROP is a refusal, not something to
    evaluate against. The Searcher's own read guard
    (searcher._schema_stamp_guard) already refuses a version-mismatched stamp
    with a structured GatewayError before initialize() can run its DROP
    branch, so the first search costs a refusal and the mismatched index is
    left untouched — documents 5 -> 5, where the pre-guard behavior destroyed
    it in place behind the very first query (REPRO7, documents 5 -> 0, then
    every further search empty until a rebuild). This preflight remains so the
    harness answers the mismatch with this JSON envelope and exit code 2
    instead of a mid-evaluation crash; detection never touches initialize();
    see schema.schema_is_current. The refusal blocks used to exist as two
    near-identical copies that drifted in wording; ``what`` names the
    operation being refused.
    """
    print(
        json.dumps(
            {
                "error": "index_rebuild_pending",
                "message": (
                    f"{settings.rag_db} is missing, unreadable, or stamped at a "
                    f"different schema version; running {what} against it would "
                    "drop and rebuild the serving index."
                ),
                "recovery": "Run index_rebuild first, then re-run.",
            },
            ensure_ascii=False,
        ),
        file=sys.stderr,
    )
    return 2


def active_documents(db_path: Path) -> int:
    """Read-only count of live documents; refuses nothing by itself."""
    import sqlite3

    connection = sqlite3.connect(db_path)
    try:
        row = connection.execute(
            "SELECT COUNT(*) FROM documents WHERE active = 1"
        ).fetchone()
        return int(row[0])
    finally:
        connection.close()


def refuse_empty_index(settings: Settings) -> int:
    """A schema-current but *empty* index is a refusal, not a 0.0 score.

    The schema check alone cannot catch this shape: a database that was
    initialize()d against the wrong (or empty) vault is stamped current and
    holds zero active rows. Scoring it once produced a committed report with
    recall 0.0 on every case and ``corpus_snapshot`` equal to
    ``sha256(b"")[:16]`` — a plausible-looking artifact of a bad run. Refuse
    before any case is searched, on the ``python -m`` path as well as the CLI
    one.
    """
    print(
        json.dumps(
            {
                "error": "index_empty",
                "message": (
                    f"{settings.rag_db} holds no active documents. A recall "
                    "score against an empty corpus measures the run, not the "
                    "retriever."
                ),
                "recovery": "Point SB_VAULT_ROOT/SB_RAG_DB at the vault that "
                "was indexed (or run index_rebuild), then re-run.",
            },
            ensure_ascii=False,
        ),
        file=sys.stderr,
    )
    return 2


def notes_below_semantic_min_tokens(db_path: Path, min_tokens: int) -> list[str]:
    """Embed-eligible notes whose active chunks *combined* are under the gate.

    ``_apply_semantic_gates`` drops a candidate when both its own chunk and
    its note-level token total sit under ``semantic_min_tokens``, so such a
    note can never be surfaced by the vector channel — a semantic miss on it
    is unmeasurable, not measured failure. Reported so a per-category 0 on
    short notes reads as coverage loss, not model quality. The note-level
    total mirrors the gate exactly (SUM over active chunks), so this list and
    the gate can never disagree about who is blind.
    Lexical-only documents (file stubs) never owe vectors and are excluded.
    """
    import sqlite3

    connection = sqlite3.connect(db_path)
    try:
        rows = connection.execute(
            "SELECT d.path FROM documents d"
            " WHERE d.active = 1 AND d.embed_state IN ('EMBEDDED', 'FAILED')"
            " AND (SELECT COALESCE(SUM(c.token_count), 0) FROM chunks c"
            "      WHERE c.path = d.path AND c.active = 1) < ?",
            (min_tokens,),
        ).fetchall()
        return [row[0] for row in rows]
    finally:
        connection.close()


def main(argv: list[str] | None = None, *, settings: Settings | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True, help="dev or test case file")
    parser.add_argument("--report", default="eval-report.json")
    parser.add_argument("--semantic", action="store_true", help="Enable the embedding backend")
    args = parser.parse_args(argv)

    settings = settings or load_settings()
    if not schema_is_current(settings.rag_db):
        return refuse_stale_index(settings, "the evaluation")
    if active_documents(settings.rag_db) == 0:
        return refuse_empty_index(settings)

    embedder = (
        build_embedder(
            settings.embed_model,
            enabled=True,
            cache_dir=settings.model_cache,
            batch_size=settings.embed_batch,
        )
        if args.semantic
        else LexicalOnlyEmbedder()
    )
    searcher = Searcher(settings.rag_db, embedder=embedder)
    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    report = run_cases(cases, searcher, db_path=settings.rag_db)
    report.corpus_snapshot = corpus_snapshot(settings.rag_db)
    report.privacy_hits = privacy_probe(searcher)
    report.index_leaks = index_side_leak(settings.rag_db)
    report.semantic_blind_notes = notes_below_semantic_min_tokens(
        settings.rag_db, searcher.semantic_min_tokens
    )

    payload = report.as_dict()
    # Provenance a bare score cannot carry: which vault was indexed and which
    # case file was scored, so a report can be reproduced (or exposed as a
    # wrong-vault artifact) after the fact.
    payload["vault_root"] = str(settings.vault_root)
    payload["cases_digest"] = hashlib.sha256(
        Path(args.cases).read_bytes()
    ).hexdigest()[:16]
    # Five gates, all of them falsifiable. The documented contract had four and
    # the code implemented three: `semantic_rank1_wins >= 1` was printed in the
    # README and in docs/evaluation.md but never evaluated, so a run reporting
    # zero semantic wins still said `passed: true`. In lexical-only mode the
    # semantic gate cannot be met by construction, so it is reported as not
    # applicable rather than silently passing or silently failing.
    semantic_applicable = args.semantic
    payload["gates"] = {
        # Scoped to title-derived cases: the 0.85 bar was calibrated on that
        # distribution, and the zero-overlap probes are designed to be weak
        # exactly where these cases are strong. The probes keep their own
        # dedicated gate below and stay in the headline recall_at_5 above.
        "title_derived_recall_at_5>=0.85": (
            report.recall_at(5, TITLE_DERIVED_CATEGORIES) >= 0.85
        ),
        "privacy_leakage==0": report.privacy_hits == 0,
        "index_side_leak==0": report.index_leaks == 0,
        "null_embedding_chunks==0": report.null_vectors == 0,
        "semantic_rank1_wins>=1": (
            report.semantic_wins >= 1 if semantic_applicable else None
        ),
    }
    payload["gates_applicable"] = {
        "semantic_rank1_wins>=1": semantic_applicable,
    }
    payload["passed"] = all(
        value for value in payload["gates"].values() if value is not None
    )
    Path(args.report).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("recall_at_5", "recall_at_1", "title_derived_recall_at_5", "semantic_rank1_wins", "null_embedding_chunks", "privacy_leakage", "index_side_leak", "gates", "passed")}, indent=2))
    return 0 if payload["passed"] else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


_ = CATEGORIES
