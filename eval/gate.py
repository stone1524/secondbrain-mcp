"""One-command retrieval gate: fresh demo-vault index, every eval case, one JSON line.

``eval.run`` scores an index that someone else built; this script builds one
from scratch in a throwaway copy of ``demo-vault`` and then scores it, so a
green run says "this checkout's retrieval is good", not "some database on this
machine is good". It exists because every earlier consolidation step moved
knowledge into this repository's own modules — the gate reuses ``run_cases``,
``privacy_probe``, ``index_side_leak`` and ``corpus_snapshot`` from
``secondbrain_mcp.eval.run`` instead of re-deriving them, so this file and the
documented harness can never disagree about what a metric means.

Usage (from the workspace root, with the project venv)::

    secondbrain-mcp/.venv/Scripts/python secondbrain-mcp/eval/gate.py \
        --model-cache /path/to/rag/model/cache

What it does:

1. copies ``demo-vault`` into a system-temp directory (the shipped
   ``.secondbrain`` state dir is excluded — the gate builds its own index, and
   the live vault at E:\\Obsidian-AI-Hub is never touched: both roots are
   asserted to sit under ``tempfile.gettempdir()`` before anything is built);
2. sets ``SB_RAG_SEMANTIC=1`` and ``SB_RAG_MODEL_CACHE`` (``--model-cache``,
   falling back to the environment variable), builds the index in-process
   with the real embedding backend, and refuses to score if the backend is
   unavailable or any vector-owing chunk ended up NULL — a lexical-degraded
   run would report semantic numbers that measure nothing;
3. runs **all** cases in ``eval/cases-dev.json`` — including the
   ``no_shared_term`` probes (zero lexical overlap with the target's title/
   stem/headings; a rank-1 there can only come from the vector channel).

Output: diagnostics on stderr, and exactly one JSON object on stdout (the
last line of output)::

    {"recall_at_5": ..., "recall_at_1": ..., "zero_overlap_hits": ...,
     "zero_overlap_total": ..., "semantic_wins": ...,
     "gates_all_passed": true, "notes": "..."}

``zero_overlap_hits`` counts probes whose target ranked in the **top 5**
(rank < 5), matching the headline recall@5 convention; the probe total is
computed from the case file, not hardcoded.

``gates_all_passed`` follows the gate definitions in ``eval.run`` for the two
families this gate is contracted on: the privacy/leak gates
(``privacy_leakage == 0`` over four casings of the protected directory, and
``index_side_leak == 0`` reading the database directly) and the recall gate
(``title_derived_recall_at_5 >= 0.85`` — scoped to the title-derived
categories exactly as run.py scopes it; the zero-overlap probes are designed
to be lexically weak and carry their own visibility instead, see
``TITLE_DERIVED_CATEGORIES``). ``eval.run``'s ``semantic_rank1_wins >= 1`` is
deliberately *not* a gate here (it remains one in ``eval.run`` itself): this
script is a fresh-index smoke gate over the demo vault, and binding its exit
code to a channel-quality minimum would couple it to embedding-model choices
— the same corpus read 0 semantic wins before the language-pair floor
calibration (2026-10) and 3 after it. ``semantic_wins`` is measured and
reported so the drift stays visible either way.

Exit codes — the script must be able to fail:

* 0  — the JSON line is valid and every gate passed;
* 1  — the run was sound but a gate failed;
* 2   — metrics are missing or untrustworthy (no model cache, embedder
  unavailable, index build failed, vector coverage broken, case file empty
  or without zero-overlap probes, roots outside the temp dir). A JSON line
  is still printed, with null metrics and the reason in ``notes``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

# The gate runs as a plain script (`python secondbrain-mcp/eval/gate.py`) from
# the workspace root, where the package is not on sys.path unless the venv
# installed it. Anchoring on __file__ (not cwd) keeps that true from any cwd.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC = PROJECT_ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from secondbrain_mcp.core.config import load_settings
from secondbrain_mcp.eval.run import (
    TITLE_DERIVED_CATEGORIES,
    corpus_snapshot,
    index_side_leak,
    notes_below_semantic_min_tokens,
    privacy_probe,
    run_cases,
)
from secondbrain_mcp.index.embed import build_embedder
from secondbrain_mcp.index.indexer import index_vault
from secondbrain_mcp.index.schema import status as index_status
from secondbrain_mcp.index.searcher import Searcher

ZERO_OVERLAP_CATEGORY = "no_shared_term"
RECALL_GATE = 0.85  # run.py: title_derived_recall_at_5 >= 0.85


def _emit(payload: dict, *, exit_code: int | None = None) -> int:
    """Print the one-line JSON contract and return the exit code it implies.

    The exit-0 contract has two halves — the line must be valid JSON *and*
    the gates must pass — so the line is round-tripped through json.loads
    before being trusted; a payload that cannot serialize is itself a
    metrics-missing failure, never a silent pass. Callers with their own
    verdict (``_broken``) pass ``exit_code`` explicitly; without it a passing
    run exits 0 and any non-passing one exits 1.
    """
    line = json.dumps(payload, ensure_ascii=False)
    try:
        json.loads(line)
    except ValueError:  # pragma: no cover - json.dumps output always parses
        print("gate: failed to serialize the summary JSON", file=sys.stderr)
        return 2
    print(line)
    if exit_code is not None:
        return exit_code
    if payload.get("gates_all_passed") is not True:
        return 1
    return 0


def _broken(reason: str) -> int:
    """Metrics missing or untrustworthy: JSON line with nulls, exit 2."""
    return _emit(
        {
            "recall_at_5": None,
            "recall_at_1": None,
            "zero_overlap_hits": None,
            "zero_overlap_total": None,
            "semantic_wins": None,
            "gates_all_passed": False,
            "notes": f"BROKEN RUN (exit 2): {reason}",
        },
        exit_code=2,
    )


def _note(*parts: object) -> None:
    print(f"gate: {'; '.join(str(part) for part in parts)}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gate", description="Fresh-index retrieval gate; one JSON line on stdout."
    )
    parser.add_argument(
        "--model-cache",
        default="",
        help="RAG model cache dir (default: $SB_RAG_MODEL_CACHE)",
    )
    parser.add_argument(
        "--cases",
        default=str(PROJECT_ROOT / "eval" / "cases-dev.json"),
        help="Eval case file (default: the committed eval/cases-dev.json)",
    )
    parser.add_argument(
        "--vault",
        default=str(PROJECT_ROOT / "demo-vault"),
        help="Source vault to copy (default: the bundled demo-vault)",
    )
    parser.add_argument(
        "--keep", action="store_true", help="Keep the temp vault for debugging"
    )
    args = parser.parse_args(argv)

    # Windows consoles default to a legacy code page; the summary must survive
    # any locale (probe ids and note paths are UTF-8).
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):  # pragma: no cover - exotic streams
            pass

    started = time.monotonic()

    model_cache = args.model_cache or os.environ.get("SB_RAG_MODEL_CACHE", "")
    if not model_cache:
        return _broken("--model-cache missing and SB_RAG_MODEL_CACHE is unset")
    if not Path(model_cache).is_dir():
        return _broken(f"model cache is not a directory: {model_cache}")

    cases_path = Path(args.cases)
    try:
        cases = json.loads(cases_path.read_text(encoding="utf-8"))
        cases_digest = hashlib.sha256(cases_path.read_bytes()).hexdigest()[:16]
    except (OSError, ValueError) as error:
        return _broken(f"cannot read cases file {cases_path}: {error}")
    zero_cases = [case for case in cases if case.get("category") == ZERO_OVERLAP_CATEGORY]
    if not cases:
        return _broken(f"case file holds no cases: {cases_path}")
    if not zero_cases:
        return _broken(
            f"case file has no '{ZERO_OVERLAP_CATEGORY}' probes: the zero-overlap "
            "metrics would be missing by construction"
        )

    workspace = Path(tempfile.mkdtemp(prefix="sb-gate-"))
    try:
        vault_copy = workspace / "demo-vault"
        # .secondbrain inside the shipped demo-vault is derived state (an
        # index.db plus lock history); the gate must build its own, and a
        # copied index would make the "fresh index" claim a lie.
        try:
            shutil.copytree(
                args.vault, vault_copy, ignore=shutil.ignore_patterns(".secondbrain")
            )
            state_root = workspace / "state"

            os.environ["SB_VAULT_ROOT"] = str(vault_copy)
            os.environ["SB_STATE_ROOT"] = str(state_root)
            os.environ["SB_RAG_DB"] = str(state_root / "index.db")
            os.environ["SB_RAG_SEMANTIC"] = "1"
            os.environ["SB_RAG_MODEL_CACHE"] = model_cache

            settings = load_settings()
        except Exception as error:  # noqa: BLE001 - reported, never a stack trace
            return _broken(f"vault copy or settings failed: {error}")
        # Positive containment check, not a blacklist: the requirement is that
        # everything this run touches lives under the system temp dir, so the
        # live vault (wherever it lives this week) can never be indexed,
        # rebuilt, or scored by mistake.
        temp_root = Path(tempfile.gettempdir()).resolve()
        for name, root in (("SB_VAULT_ROOT", settings.vault_root), ("SB_STATE_ROOT", settings.state_root)):
            if temp_root not in root.parents:
                return _broken(f"{name} resolved outside the system temp dir: {root}")

        _note(f"vault copy at {vault_copy}")
        try:
            embedder = build_embedder(
                settings.embed_model,
                enabled=True,
                cache_dir=settings.model_cache,
                batch_size=settings.embed_batch,
            )
        except Exception as error:  # noqa: BLE001 - reported, never a stack trace
            return _broken(f"embedding backend unavailable: {error}")

        try:
            build = index_vault(
                settings.vault_root, settings.rag_db, embedder=embedder, force=True
            )
        except Exception as error:  # noqa: BLE001 - reported, never a stack trace
            return _broken(f"index build failed: {error}")

        db_state = index_status(settings.rag_db)
        _note(
            f"indexed {build.indexed} docs / {build.chunks} chunks, "
            f"embedded {build.embedded_chunks}, failures {build.embedding_failures}"
        )
        if build.embedding_failures or db_state["null_embedding_chunks"]:
            return _broken(
                "vector coverage incomplete under SB_RAG_SEMANTIC=1 "
                f"(embedding_failures={build.embedding_failures}, "
                f"null_embedding_chunks={db_state['null_embedding_chunks']}); "
                "the semantic metrics would measure nothing"
            )
        if db_state["documents"] == 0:
            return _broken("the freshly built index holds no active documents")

        searcher = Searcher(
            settings.rag_db,
            embedder=embedder,
            rrf_k=settings.rrf_k,
            rrf_depth=settings.rrf_depth,
            semantic_floor=settings.semantic_floor,
            semantic_floor_cross=settings.semantic_floor_cross,
            semantic_min_tokens=settings.semantic_min_tokens,
            stub_body_chars=settings.stub_body_chars,
            stub_penalty=settings.stub_penalty,
        )
        report = run_cases(cases, searcher, db_path=settings.rag_db)
        report.corpus_snapshot = corpus_snapshot(settings.rag_db)
        report.privacy_hits = privacy_probe(searcher)
        report.index_leaks = index_side_leak(settings.rag_db)
        report.semantic_blind_notes = notes_below_semantic_min_tokens(
            settings.rag_db, searcher.semantic_min_tokens
        )

        zero_hits = sum(
            1 for case in report.cases
            if case.category == ZERO_OVERLAP_CATEGORY and case.rank is not None and case.rank < 5
        )
        # Gate definitions lifted verbatim from eval.run's gate block for the
        # two contracted families. semantic_rank1_wins>=1 is intentionally a
        # reported metric, not a gate here — see the module docstring.
        gates = {
            "title_derived_recall_at_5>=0.85": (
                report.recall_at(5, TITLE_DERIVED_CATEGORIES) >= RECALL_GATE
            ),
            "privacy_leakage==0": report.privacy_hits == 0,
            "index_side_leak==0": report.index_leaks == 0,
        }
        elapsed = time.monotonic() - started
        notes = "; ".join(
            part
            for part in (
                f"model={settings.embed_model}",
                (
                    f"cases={len(report.cases)} (zero_overlap={len(zero_cases)}, "
                    f"title_derived={sum(1 for c in report.cases if c.category != ZERO_OVERLAP_CATEGORY)})"
                ),
                f"cases_digest={cases_digest}",
                f"corpus_snapshot={report.corpus_snapshot}",
                (
                    f"docs={db_state['documents']} chunks={db_state['chunks']} "
                    f"embedded={db_state['embedded_chunks']}"
                ),
                "zero_overlap_hits = probes whose target ranked in top-5",
                f"semantic_blind_notes={report.semantic_blind_notes or '[]'}",
                "gate detail: "
                + ", ".join(
                    f"{name}={value}" for name, value in gates.items()
                )
                + f" (title_derived_recall@5="
                f"{round(report.recall_at(5, TITLE_DERIVED_CATEGORIES), 4)}, "
                f"privacy={report.privacy_hits}, leak={report.index_leaks})",
                (
                    "run.py's semantic_rank1_wins>=1 gate is reported as "
                    f"semantic_wins={report.semantic_wins}, not gated here"
                ),
                f"temp={workspace}",
                f"elapsed={elapsed:.1f}s",
            )
        )
        _note(f"scored {len(report.cases)} cases in {elapsed:.1f}s")
        return _emit(
            {
                "recall_at_5": round(report.recall_at(5), 4),
                "recall_at_1": round(report.recall_at(1), 4),
                "zero_overlap_hits": zero_hits,
                "zero_overlap_total": len(zero_cases),
                "semantic_wins": report.semantic_wins,
                "gates_all_passed": all(gates.values()),
                "notes": notes,
            }
        )
    finally:
        if args.keep:
            _note(f"--keep: temp workspace retained at {workspace}")
        else:
            shutil.rmtree(workspace, ignore_errors=True)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
