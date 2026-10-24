# Evaluation

## Why this document exists

The production system reported **Recall@5 = 1.00**. The same vault, probed with
twenty realistic queries, returned the right note in the top 5 about **60%** of
the time. Both numbers were measured honestly; the difference is what the metric
was measuring.

Tracing the gap found five independent defects in the evaluation, not in the
retriever:

1. **The nightly run used six hand-written cases**, not the 25-case file that sat
   in the repository unused.
2. **Two of those six narrowed `paths` to `90_Agent/logs`** — a directory holding
   exactly one document. Recall@5 on a one-document corpus is 1.0 by
   construction.
3. **The evaluated default scope held about 22 documents.** With five result
   slots, roughly 73% of the pool consisted of acceptable answers.
4. **Two of the three gates could not fail.** The traceability predicate was
   tautological by construction, and the privacy probe targeted a zone that is
   excluded at index time, so it could never return a hit.
5. **The query glossary had been extended using the two failing cases**, with no
   holdout. The two misses (`per-06`, `per-09`) each had a dedicated entry added
   afterwards. The score measured fit to a set that had been tuned on itself.

A frozen eval set does not merely stop measuring; it keeps returning a number
that looks like a guarantee.

## What this harness does differently

| Risk | Mitigation |
|---|---|
| Cases selected to pass | Six mechanical categories generated from note titles and headings, scored without filtering — plus a hand-written zero-overlap probe set (see below) |
| No holdout | Not yet solved: `cases-dev.json` is regenerated from the vault (CI regenerates and diffs it, so it cannot lag policy changes); a separate `cases-test.json` holdout is a roadmap item — the demo vault's 8 probe-able notes are all needed to cover the categories |
| Metric too lenient | Recall@5 **and** rank-1, reported per category, every category listed (empty ones as `cases: 0`) |
| Gates that cannot fail | Every gate has a reachable failure state, verified by deliberately breaking it |
| Unreproducible numbers | Every report records a corpus snapshot hash, the vault root, and a digest of the case file |
| Testing only what is easy | Cases include `90_Agent` and `00_Inbox`, the areas the old evaluator never touched |
| A category that measures the special case, not the behavior | `paraphrase`/`vague_topic`/`cross_lingual` queries wrap the title in templates the searcher strips — the report's `category_notes` states this; `no_shared_term` is the category that cannot be answered by identity at all |

## Categories

| Category | What it tests | Example |
|---|---|---|
| `keyword` | literal term present in the note | a note's own title |
| `paraphrase` | same intent, different words | 「关于 X 的内容」 |
| `proper_noun` | product / model / project name | a section heading |
| `technical` | CLI, API, or code identifier | a backticked token |
| `cross_lingual` | same intent in the other language | English query, Chinese note |
| `vague_topic` | under-specified reference | 「那篇讲 X 的笔记」 |
| `no_shared_term` | zero lexical overlap with the target's title/stem/headings — a rank-1 can only come from the vector channel (or body-term luck, which the win predicate separates) | 「示范花园冬天多久浇一次水」 → Watering Schedule |

The `no_shared_term` probes are hand-written against the demo vault and
**validated at build time**: `build_cases` fails loudly if a probe shares any
token with its target's identity surface, because a probe that quietly leaks a
title token silently degrades into another title match. On another vault the
category is simply empty and reports `cases: 0`.

## Gates

```
title_derived_recall_at_5 >= 0.85   # the title/stem-derived categories this bar was calibrated on
semantic_rank1_wins  >= 1           # proves the vector channel is not dead weight (probes; --semantic only)
null_embedding_chunks == 0          # every document that should be embedded, is
privacy_leakage      == 0           # probed under four casings of the protected dir
index_side_leak      == 0           # rows in the db whose path is inside 95_Private
```

The recall gate is scoped to the title-derived categories because that is the
distribution its 0.85 threshold was calibrated on; the zero-overlap probes
are *designed* to be lexically weak, and folding them into one aggregate
would demand that a lexical-only CI run answer zero-overlap queries — a gate
that can never go green, the unfalsifiable-gate defect in reverse. The probes
stay fully visible instead: the headline `recall_at_5` counts every case,
`by_category` reports the probe row, and the probes' quality bar **is** the
semantic gate.

A semantic win means the vector channel changed the rank-1 answer: hybrid
ranks an expected note first *and* the lexical channel's own rank-1 was not
it. The first implementation demanded the entire lexical top-5 miss the note
— on a 9-document corpus the top-5 covers 5/9 of the pool, so the gate read
zero structurally, regardless of vector quality.

The semantic gate runs only under `--semantic`. In lexical-only mode it is
reported as `null` (not applicable) rather than `true`, because a gate that
returns "pass" for a capability that was never exercised is how the previous
system's metrics became decorative. The `privacy_leakage` probe depends on the
search layer refusing the private zone, which makes it structurally unable to
fail on a read-side regression that still indexed the rows — `index_side_leak`
reads the database directly to cover that half.

Gates are executed by CI (`.github/workflows/ci.yml`) after the demo index is
built, so a change that breaks title-derived recall or leaks a private path
into the index cannot merge green. Two things CI does **not** cover and that
a green run therefore does not imply: the semantic gate (CI has no model
cache and never runs `--semantic`) and embedding-dependent behavior in
general — closing that needs a cached-model CI job (roadmap). CI also
regenerates `eval/cases-dev.json` from the vault and diffs it against the
committed file, so the case set cannot lag a policy change the way it once
did (a case kept a `paths` narrowing for a zone that had already become
default scope).

The semantic gate is the one that would have caught the production
regression. A hybrid retriever whose semantic channel never changes a rank-1
is not a hybrid; it is a keyword search with an expensive appendage. The
production system would have scored **0** on this gate across every probe.

## Current results

The runs below are the historical **live-vault** progression, scored on that
vault's 36-case dev file — kept as history, not as a claim about the
committed demo set. The demo-vault set committed in this repository has 43
cases (28 title-derived + 15 zero-overlap probes) and is what CI scores; its
current read is recorded in the probe note below.

```
recall_at_5   0.750
recall_at_1   0.444
semantic      0 wins
```

After the retrieval rewrite, same cases, semantic enabled:

```
recall_at_5   0.861
recall_at_1   0.611
semantic      7 rank-1 wins
null vectors  0
privacy       0
all gates     pass
```

After the schema-v2 posting fixes (title-in-index, df-per-document,
script-split tokens, hyphen segments, file stem in the surface), same cases on
the same real vault, semantic enabled. The prior code reproduces 0.861
exactly — the comparison is honest:

```
recall_at_5   1.000   (0.861 -> 1.000, zero regressed cases)
recall_at_1   0.694   (0.611 -> 0.694)
null vectors  0
privacy       0
```

After the structural-phrase identity fix (chunks.title, tiered identity vs
body mention, wrapper-stripped query cores, note-level stub gate, PHRASE_BONUS
applied at fusion, evidence tie-break on fused-score ties):

```
recall_at_5   1.000
recall_at_1   0.972   (0.694 -> 0.972)
null vectors  0
privacy       0
```

The single remaining rank-1 loss is `DRAFT` — a generic identifier present in
several PCB-standard notes, where the aggregate index note holds the strongest
lexical claim; no identity signal exists to disambiguate and none is
fabricated for it. Note: the hybrid rank@1 (0.972) now meets the lexical-only
rank@1 exactly; before the evidence tie-break, the semantic channel was
*demoting* correct rank-1 answers (0.944 < 0.972) by tying at 1/61 against
path-sorted noise. A tie at one-channel-RRF is structural, so ties break
toward literal matched evidence.

**A note the honest harness must record:** semantic rank-1 wins was 7 -> 5 ->
0 across those steps, and that case set could not measure the vector channel
at all — every mechanical category derives its query from the note's title or
heading, so once the lexical channel legitimately recognizes that identity,
no case can be won by vectors. The no-shared-term probe set promised above
now exists and is validated at build time. Its first measured read (before
the language-pair calibration) was recall@5 0.837 with 8/15 probes in top-5
and **0** semantic wins; after the per-language-pair floor calibration
(2026-10, same model, fresh index via `eval/gate.py`):

```
recall@5  (all 43 cases)          0.930   (probes alone: 12/15 in top-5)
recall@1                           0.884
title-derived recall@5             1.000
semantic rank-1 wins               3       run.py's gate reads green
```

What the probes show now:

* Same-language probes are answered — by the **lexical** channel, through
  body-term overlap. The lexical rank-1 already resolves them, so they are
  not semantic wins; they demonstrate that "zero overlap with the title" is
  not "zero overlap with the note" on a small corpus.
* The cross-language probes split by direction. zh→en true hits (cos
  0.4308–0.5323) are admitted by the cross floor (`semantic_floor_cross`,
  0.42; same-pair noise in that band measures ≤ 0.4099) and one is a
  rank-1 win. The note's language is decided by its **title** (then
  heading, then chunk text), so bilingual list notes — 鸟种清单's Latin
  species section — stay on their true side of the boundary.
* `设备清单` and `鸟种清单` are no longer `semantic_blind_notes`: the
  minimum-token gate now measures substance at note granularity (a chunk
  over the bar, or the note's chunks combined), so a section-split list
  note is reachable by vectors; near-empty placeholders fail both tests and
  stay out.
* Three en→zh probes remain misses, and three calibration attempts measured
  them **model-bound**, not calibration-bound: a direction-specific 0.36
  floor, a weighted semantic vote for lexically-mute cross-language notes,
  and title-prepended passage embedding each admitted or promoted more
  noise than signal (the first two cost 4 rank-1 answers for zero new
  hits; the third lost a probe hit). The true hits sit at cos 0.37–0.40
  with 3–4 wrong same-corpus notes ahead of them in the model's own
  ranking — no floor, weight, or surface change reorders that.

Whether to switch to a multilingual model is a resource decision (roadmap),
not a harness defect. The scale measures the gap; closing it is separate
work.

## Shadow comparison

Retrieval was also compared against the system it replaced, query by query, on
the same vault (`eval/shadow.py`). Agreement with a system that scores 60% is not
a goal, so the gate is **correctness**, not overlap:

```
queries        18
old correct    15 / 18
new correct    17 / 18
set overlap    0.44   (reported as a warning)
```

Low overlap with higher correctness is the expected outcome when the old ranking
was itself the defect. Three queries the old system missed, the new one finds;
one query it found, the new one does not — a long title retyped with full-width
punctuation, addressed by normalizing the phrase-match key.

## Running it

```bash
# Build cases from a vault
python -m secondbrain_mcp.eval.build_cases --vault "$SB_VAULT_ROOT" --out eval/cases-dev.json

# Score
python -m secondbrain_mcp.eval.run --cases eval/cases-dev.json --semantic \
    --report eval/report.json

# Compare against a Node implementation
python -m secondbrain_mcp.eval.shadow --queries eval/shadow-queries.json \
    --report eval/shadow-report.json
```

Thresholds are configuration (`SB_SEMANTIC_FLOOR`, `SB_RRF_K`, …), so a change to
ranking must be justified by a re-run, not by an argument.
