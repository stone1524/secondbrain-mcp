# secondbrain-mcp lexical scale curve

- generated: 2026-10-24T13:31:12+08:00 (local wall clock)
- command: `python.exe secondbrain-mcp/bench/scale.py --quick --repeats 1`
- python: 3.11.15 | platform: Windows-10-10.0.26200-SP0 | cpus: 32
- mode: SB_RAG_SEMANTIC=0 (lexical only, verified via load_settings().semantic_enabled=False in each child)
- repeats per tier: 1
- tier sizes: [200, 1000]
- corpus: deterministic synthetic vault (SHA-256 counter stream); note i has identical bytes in every tier (one stream + modular zone bucketing), so smaller tiers are prefixes of larger ones
- memory method: ctypes psapi.GetProcessMemoryInfo(PROCESS_MEMORY_COUNTERS), 100ms sampling thread + OS PeakWorkingSetSize
- total elapsed: 10.2s of the 600s budget

## Curve

| notes | runs | vault build ms | cold rebuild ms | ms/note | indexed | chunks | p50 ms | p95 ms | mean ms | zero-hit | peak WS MB | WS/note B | rebuild-phase peak MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | 1/1 | 121 | 1440 | 7.202 | 200 | 399 | 5.2 | 7.4 | 5.3 | 0 | 27.9 | 146165.8 | 27.6 |
| 1000 | 1/1 | 555 | 6428 | 6.428 | 1000 | 1999 | 19.8 | 33.4 | 20.9 | 0 | 32.8 | 34418.7 | 29.0 |

## Scaling ratios

| from -> to | note ratio | rebuild ratio | rebuild exponent | p50 ratio | p95 ratio | p95 exponent | peak-WS ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| 200 -> 1000 | 5.0 | 4.46 | 0.929 | 3.81 | 4.51 | 0.936 | 1.18 |

exponent = log(time ratio) / log(note ratio); 1.0 = exactly linear, > 1.1 = superlinear (the tolerance absorbs run-to-run noise).

## Run notes

- no 10000-note tier was requested; the *_10k summary fields are null

## Measurement provenance

- cold rebuild: `index_vault(vault, db, embedder=None, force=True)` on a fresh sqlite file, timed with `time.perf_counter()` in the child (src/secondbrain_mcp/index/indexer.py).
- lexical search: `Searcher(db, embedder=None).search(Query(text=..., mode='lexical'))`, one Searcher reused, 30 queries, 1 untimed warm-up excluded (src/secondbrain_mcp/index/searcher.py).
- percentiles: nearest-rank.
- memory: per-tier child process; OS PeakWorkingSetSize + 100ms sampled working set attributed by phase.
- synthetic vaults live under the system temp directory and are deleted after each tier; the real vault is never touched.
