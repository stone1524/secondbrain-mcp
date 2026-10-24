# secondbrain-mcp lexical scale curve

- generated: 2026-10-24T17:48:26+08:00 (local wall clock)
- command: `python.exe bench/scale.py --tiers 200,1000,10000 --repeats 3`
- python: 3.11.15 | platform: Windows-10-10.0.26200-SP0 | cpus: 32
- mode: SB_RAG_SEMANTIC=0 (lexical only, verified via load_settings().semantic_enabled=False in each child)
- repeats per tier: 3 (fresh children; noisy scalars are medians, per-repeat values in the JSON)
- tier sizes: [200, 1000, 10000]
- corpus: deterministic synthetic vault (SHA-256 counter stream); note i has identical bytes in every tier (one stream + modular zone bucketing), so smaller tiers are prefixes of larger ones
- memory method: ctypes psapi.GetProcessMemoryInfo(PROCESS_MEMORY_COUNTERS), 100ms sampling thread + OS PeakWorkingSetSize
- total elapsed: 231.5s of the 600s budget

## Curve

| notes | runs | vault build ms | cold rebuild ms | ms/note | indexed | chunks | p50 ms | p95 ms | mean ms | zero-hit | peak WS MB | WS/note B | rebuild-phase peak MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | 3/3 | 109 | 570 | 2.850 | 200 | 399 | 4.2 | 5.6 | 4.2 | 0 | 30.9 | 161771.5 | 28.0 |
| 1000 | 3/3 | 560 | 3416 | 3.416 | 1000 | 1999 | 12.1 | 24.0 | 12.4 | 0 | 32.1 | 33611.8 | 31.8 |
| 10000 | 3/3 | 5724 | 58190 | 5.819 | 10000 | 19999 | 105.7 | 189.8 | 112.5 | 0 | 70.4 | 7378.5 | 40.6 |

## Scaling ratios

| from -> to | note ratio | rebuild ratio | rebuild exponent | p50 ratio | p95 ratio | p95 exponent | peak-WS ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| 200 -> 1000 | 5.0 | 5.99 | 1.112 | 2.88 | 4.29 | 0.904 | 1.04 |
| 1000 -> 10000 | 10.0 | 17.03 | 1.231 | 8.74 | 7.91 | 0.898 | 2.2 |

exponent = log(time ratio) / log(note ratio); 1.0 = exactly linear, > 1.1 = superlinear (the tolerance absorbs run-to-run noise).

## Measurement provenance

- cold rebuild: `index_vault(vault, db, embedder=None, force=True)` on a fresh sqlite file, timed with `time.perf_counter()` in the child (src/secondbrain_mcp/index/indexer.py).
- lexical search: `Searcher(db, embedder=None).search(Query(text=..., mode='lexical'))`, one Searcher reused, 30 queries, 1 untimed warm-up excluded (src/secondbrain_mcp/index/searcher.py).
- percentiles: nearest-rank.
- memory: per-tier child process; OS PeakWorkingSetSize + 100ms sampled working set attributed by phase.
- synthetic vaults live under the system temp directory and are deleted after each tier; the real vault is never touched.
