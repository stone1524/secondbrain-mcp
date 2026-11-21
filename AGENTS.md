# AGENTS.md — secondbrain-mcp (AI Agent Contract)

## 1. Layering & Module Graph (Downward-Only Imports)

```
adapters/   mcp_stdio.py, cli.py, healthcheck.py   [Wire / CLI only]
  ↓
tools/      registry.py                            [Input schema, validation, lazy index guard]
  ↓
contracts/  responses.py                           [Pydantic outputSchema per tool, extra="forbid"]
  ↓
services/   notes.py, archive.py, review.py        [Hash-locked mutations, audit intent/outcome]
  ↓
index/      indexer.py, searcher.py, graph.py, text.py, embed.py, schema.py
  ↓
core/       policy.py, locking.py, atomic.py, audit.py, errors.py, config.py
```

- `core/policy.py` imports NOTHING from package. Single source of zone rules (`95_Private`, `.obsidian`, `98_Archive`, `90_Agent`, `GENERATED`, `LEXICAL_ONLY`, `STANDARD`).

## 2. Hard Invariants & Line-Level Pins

| Invariant | Location | Enforcement Test |
|---|---|---|
| `title TEXT NOT NULL DEFAULT ''` at `schema.py:104` | `src/secondbrain_mcp/index/schema.py:104` | `tests/unit/test_docs_consistency.py` |
| `stub_body_chars` / `stub_penalty` defaults & fusion lines | `src/secondbrain_mcp/index/searcher.py` & `docs/architecture.md` | `tests/unit/test_docs_consistency.py` (update doc + test together if lines shift) |
| 14-tool surface & Pydantic `output_model` per tool | `tools/registry.py`, `contracts/responses.py` | `tests/unit/test_contracts.py`, `tests/e2e/test_mcp_wire.py`, `packaging/smoke.py` |
| Conditional response keys (`exclude_unset=True`) | `contracts/responses.py` | `test_contracts.py::test_conditional_keys_per_arm` (new fields MUST be default-unset optional) |
| Mock targets in existing tests | `Path.stat` (`test_index.py:275`), `NotePath.from_disk` (`test_notes_input_validation.py:448`), `registry.get_meta` (`test_registry_stale_guard.py:295`), `indexer._walk` (`test_indexer_convergence.py:151`) | Do not bypass these symbols on their tested paths |
| Security redlines | `95_Private` 4-layer case-insensitive deny; `expected_hash` re-verified inside `FileLock`; no physical delete; `audited()` hash-chained log | `tests/unit/test_security_core.py`, `tests/unit/test_policy.py` |

## 3. Environment & Deployment Sync

- **Dev venv**: `.venv/Scripts/python.exe` (Editable install via `.venv/Lib/site-packages/_editable_impl_secondbrain_mcp.pth`; contains absolute path to `src/` — update `.pth` if repo moves).
- **Prod venv**: `E:/Obsidian-AI-Hub/Runtime/venvs/rag/Scripts/python.exe` (Non-editable wheel copy).
- **Sync Prod Command** (run after `packaging/smoke.py` builds `dist/*.whl`):
  ```bash
  uv pip install --python "E:/Obsidian-AI-Hub/Runtime/venvs/rag/Scripts/python.exe" --reinstall --no-deps dist/secondbrain_mcp-0.2.0-py3-none-any.whl
  ```

## 4. A0 Release Gate Sequence (All Must Exit 0 Before Completion Claim)

```bash
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m secondbrain_mcp.eval.build_cases --vault demo-vault --out eval/cases-dev.check.json && git diff --exit-code --no-index eval/cases-dev.json eval/cases-dev.check.json && rm -f eval/cases-dev.check.json
.venv/Scripts/python.exe -m secondbrain_mcp.adapters.cli --vault demo-vault index
.venv/Scripts/python.exe -m secondbrain_mcp.eval.run --cases eval/cases-dev.json --report eval-report.json
.venv/Scripts/python.exe -m secondbrain_mcp.adapters.healthcheck
.venv/Scripts/python.exe stress/stress.py
.venv/Scripts/python.exe packaging/smoke.py
```
