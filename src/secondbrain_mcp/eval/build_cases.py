"""Build evaluation cases from the live vault.

Dev cases are for tuning; test cases are a holdout and must not be inspected
while changing ranking parameters (see eval/run.py for why the production
evaluator's 1.00 was an artefact of a frozen, self-selected case set).

Queries are derived mechanically from note titles and headings so they are
reproducible, then hand-adjusted per category:

  keyword       — a term lifted verbatim from the note
  paraphrase    — a rephrasing that shares no literal term
  proper_noun   — a product, model, or project name
  technical     — a CLI, API, or code identifier
  cross_lingual — the same intent in the other language
  vague_topic   — "that note about X"
  no_shared_term — hand-written probes that share no token with the note's
                   title/stem/headings (see NO_SHARED_TERM_PROBES below)

Usage:
    python -m secondbrain_mcp.eval.build_cases --vault <path> --out eval/cases-dev.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from ..core.policy import in_default_scope
from ..index.text import tokenize

SKIP_PREFIXES = ("95_Private", "98_Archive", ".obsidian", "30_Resources/FileIndex", "40_Persona/Model")

# Hand-curated probes whose queries share **no lexical token** with the target
# note's identity surface (title, file stem, headings). Every mechanically
# generated category above embeds that identity verbatim, so once the lexical
# channel recognizes titles — which it now legitimately does — those cases can
# never measure the vector channel: `semantic_rank1_wins` was structurally 0 on
# the whole set. These probes are the only cases whose rank-1 answer can come
# from semantics alone. Each entry pairs a same-language descriptive paraphrase
# with the same intent in the other language, the two shapes the title-derived
# generator cannot produce.
#
# The table is validated at build time (see _assert_no_shared_terms): a probe
# that leaks an identity token fails the build loudly instead of silently
# degrading into another title match — a probe set that quietly stops probing
# is the "gate that cannot fail" defect in miniature. On a vault that is not
# the demo vault the category is simply empty; eval/run.py reports it as
# cases: 0 rather than omitting it.
NO_SHARED_TERM_PROBES: dict[str, tuple[str, ...]] = {
    "00_Inbox/Conversations/2026-03-01-观鸟记录整理.md": (
        "协会的野外观察总结多久交一次",
        "how often does the club want the sighting logs compiled",
    ),
    "00_Inbox/Web/镜头清洁指南.md": (
        "how often should I wipe the front glass of my spotting scope",
        "单筒望远镜的物镜多久保养一次",
    ),
    "10_Notes/watering-schedule.md": (
        "示范花园冬天多久浇一次水",
        "how frequently is the fern bed watered during summer",
    ),
    "10_Notes/设备清单.md": (
        "协会有几台双筒和单筒可以外借",
        "how many binoculars does the club keep in the shared cabinet",
    ),
    "20_Reference/birdhouse-maintenance.md": (
        "when should the nesting boxes be cleaned out",
        "繁殖季结束后鸟屋要怎么维护",
    ),
    "20_Reference/观察点.md": (
        "涨潮前后去哪里蹲守比较合适",
        "where are the hides at the north bank of the wetland",
    ),
    "20_Reference/鸟种清单.md": (
        "湿地一共观察到多少种鸟",
        "which species have been seen at the wetland so far",
    ),
    "90_Agent/research/2026-02-retrieval-pilot.md": (
        "嵌入模型升级前要不要先跑一轮对照实验",
    ),
}


def _visible_notes(vault: Path) -> list[Path]:
    notes: list[Path] = []
    for file in vault.rglob("*.md"):
        rel = file.relative_to(vault).as_posix()
        if any(rel.startswith(prefix) for prefix in SKIP_PREFIXES):
            continue
        notes.append(file)
    # Sorted, not directory-order: rglob walks in OS readdir order, which is
    # not sorted on every filesystem — case ids would differ between the
    # machine that generated eval/cases-dev.json and the CI step that
    # regenerates and diffs it.
    return sorted(notes)


def _headings(content: str) -> list[str]:
    return [
        match.group(1).strip()
        for match in re.finditer(r"^#{1,6}\s+(.+)", content, re.MULTILINE)
    ]


def _title(content: str, file: Path) -> str:
    headings = _headings(content)
    return headings[0] if headings else file.stem


def _identity_terms(content: str, file: Path) -> set[str]:
    """Every token of the note's identity surface: H1 title, file stem, and
    all headings — the fields the lexical channel's structural phrase match
    and the stem/title postings recognize."""
    material = " ".join([_title(content, file), file.stem, *_headings(content)])
    return set(tokenize(material))


def _assert_no_shared_terms(query: str, identity: set[str], target: str) -> None:
    overlap = identity & set(tokenize(query))
    if overlap:
        raise ValueError(
            "no_shared_term probe leaks identity terms into its query "
            f"({target}): {sorted(overlap)}"
        )


def build(vault: Path, *, per_category: int = 6) -> list[dict]:
    cases: list[dict] = []
    notes = _visible_notes(vault)
    probe_budget = sum(len(probes) for probes in NO_SHARED_TERM_PROBES.values())
    for file in notes:
        rel = file.relative_to(vault).as_posix()
        content = file.read_text(encoding="utf-8", errors="replace")
        title = _title(content, file)
        headings = _headings(content)
        if not title:
            continue

        def add(category: str, query: str, target: str = rel, *, cap: int | None = None) -> None:
            limit = per_category if cap is None else cap
            if len([case for case in cases if case["category"] == category]) >= limit:
                return
            if any(case["query"] == query for case in cases):
                return
            case: dict = {
                "id": f"{category}-{len(cases):03d}",
                "category": category,
                "query": query,
                "expected": [target],
            }
            # The archive is the only zone outside default results (policy:
            # 90_Agent was widened into the default scope because hiding 41%
            # of a live corpus hid its densest notes). A case targeting a
            # zone that needs an explicit ask carries the narrowing prefix,
            # or it can never be answered by any retrieval configuration —
            # the same "gate that cannot fail, backwards" defect the old
            # evaluator had.
            if not in_default_scope(target):
                top = target.split("/", 1)[0]
                case["paths"] = [top]
            cases.append(case)

        add("keyword", title)
        if headings:
            add("proper_noun", headings[min(1, len(headings) - 1)])
        # Technical: the first backticked identifier in the note, if any.
        match = re.search(r"`([A-Za-z_][\w.-]{2,40})`", content)
        if match:
            add("technical", match.group(1))
        # Paraphrase: strip the title's words and ask about it obliquely.
        add("paraphrase", f"关于{title}的内容")
        # Vague: an explicitly under-specified reference.
        add("vague_topic", f"那篇讲{title}的笔记")
        # Cross-lingual: the same intent expressed in the other language. A
        # placeholder like "topic0 topic1" is not a cross-lingual query — it has
        # no meaning in either language and would make the category unmeasurable.
        if re.search(r"[\u3400-\u9fff]", title):
            add("cross_lingual", f"what does my note say about {file.stem.replace('-', ' ')}")
        else:
            add("cross_lingual", f"关于 {file.stem.replace('-', ' ')} 的记录")
        # Zero-overlap probes for this note, if the table has any.
        if rel in NO_SHARED_TERM_PROBES:
            identity = _identity_terms(content, file)
            for probe in NO_SHARED_TERM_PROBES[rel]:
                _assert_no_shared_terms(probe, identity, rel)
                add("no_shared_term", probe, cap=probe_budget)
    return cases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vault", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-category", type=int, default=6)
    args = parser.parse_args(argv)

    cases = build(Path(args.vault), per_category=args.per_category)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    counts: dict[str, int] = {}
    for case in cases:
        counts[case["category"]] = counts.get(case["category"], 0) + 1
    print(json.dumps({"cases": len(cases), "by_category": counts}, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
