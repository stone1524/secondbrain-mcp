# 提交计划 —— v0.2.0

> 状态：**方案，未执行**。本文件由发布准备流程生成。发布准备员不执行任何 git 写操作（不 add / commit / tag / push）；下列命令供执行者复核后自行运行。

## 先说清楚现状

任务描述把五轮改动当作「全部未提交」约 50+ 文件。核对结果不是这样——五轮的改动已经提交，但**工作区另有一批本轮（第 6 轮）的未提交改动**，是本文档第一版遗漏的：

```
$ git -C secondbrain-mcp status --short
 M bench/scale-report.md
 M bench/scale.py
 M docs/threat-model.md
 M eval/gate.py
 M src/secondbrain_mcp/index/indexer.py
 M src/secondbrain_mcp/index/schema.py
 M src/secondbrain_mcp/index/searcher.py
 M stress/stress.py
?? _subjects.txt
?? docs/commit-plan.md
?? docs/release-notes-draft.md
?? site-packages_subjects.txt
?? tests/unit/test_search_hot_path.py
?? uv.lock
```

67 个文件的改动**已经提交**在本地 `main` 的 8 个提交里（`789303a`..`c7fb7bb`），只是尚未推送。已核对：这 8 个提交的文件集两两不重叠，并集恰为 `origin/main..HEAD` 的 67 个文件。

所以本文件分三部分：

- **第一部分（A）**：把已提交的 8 个提交整理成一个推送序列。这是**推不推、怎么推**的方案，不是重新提交。A7/A8 各有一行工作区修正需要随推送一并提交（见 B3）。
- **第二部分（B）**：确实还未提交的内容——`uv.lock`、`bench/scale-report.md` 的规模曲线重跑，以及**本轮的热路径改动**（B3）。
- **第三部分**：待用户决策。

如果执行者的本意是把 67 个文件全部 **squash 重组成 6–10 个新提交**，那需要 `git reset --soft origin/main` 后重来——这会重写历史，属于需要明确决策的动作，见文末「待用户决策」第 1 条。本文件不把这当成默认路径。

---

## 第一部分（A）：推送 8 个已提交的变更

现有 8 个提交的主题分界是清楚的，提交信息风格与仓库既有历史一致（`fix:` / `test:` / `docs:` / `refactor:` 前缀 + 全小写英文、无句号、具体动词）。建议保持原样推送，不重排。

### A0 — 推送前门禁（全部提交之前）

```bash
cd secondbrain-mcp
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m secondbrain_mcp.eval.build_cases \
    --vault demo-vault --out eval/cases-dev.check.json
git diff --exit-code --no-index eval/cases-dev.json eval/cases-dev.check.json
rm -f eval/cases-dev.check.json
.venv/Scripts/python.exe -m secondbrain_mcp.adapters.cli --vault demo-vault index
.venv/Scripts/python.exe -m secondbrain_mcp.eval.run \
    --cases eval/cases-dev.json --report eval-report.json
.venv/Scripts/python.exe -m secondbrain_mcp.adapters.healthcheck
.venv/Scripts/python.exe stress/stress.py
.venv/Scripts/python.exe packaging/smoke.py
```

本次准备流程中这 8 项**已全部实跑通过**（结果见 `docs/release-notes-draft.md` 的「发布前核对记录」）。还需执行者补跑一项，本机跑不成：

```bash
# 需要模型缓存路径，本机 SB_RAG_MODEL_CACHE 未设且无 fastembed 缓存目录
.venv/Scripts/python.exe eval/gate.py --model-cache <path-to-model-cache>
```

不跑这一项的后果：文档中 `recall@5 0.930 / semantic_rank1_wins 3` 那组数字在本次发布前**未经复核**。

---

### A1 — `789303a` refactor: retire the v1 module tree

- 文件（18 个，全为删除）：`eval-report.json`、`src/secondbrain_mcp/{archive,audit,hashing,locking,paths,retrieval,server,tools}.py`、`tests/{conftest,test_archive,test_audit,test_hashing,test_locking,test_paths,test_retrieval,test_server_e2e,test_tools}.py`
- 现存信息：`refactor: retire the v1 module tree`
- 建议保持不变。−2386 行、零新增，主题单一。
- 门禁：`pytest -q`（确认没有任何测试还在引用 v1 模块）、`ruff check .`
- 注意：这一步单独存在时包是不可用的（`__init__.py` 的清理在 `2e5ca34` 里）。若要保证每个提交都可发布，把 A1 与 A4 合并；若只求推送历史可读，保持原样。

### A2 — `c9eff5c` fix: close the write-safety and audit gaps found across three audits

- 文件（7 个）：`src/secondbrain_mcp/core/{audit,config,errors,policy}.py`、`src/secondbrain_mcp/services/{archive,notes,review}.py`
- 建议保持不变。这一提交承载了本变更集最重的安全内容（移动竞态双锁、归档/恢复锁内复检、审计链跨进程串行化、`audited()` 统一留痕、Win32 尾点路径拒绝、`PRIVATE_DENY` 统一）。
- 门禁：`pytest tests/unit/test_security_core.py tests/unit/test_archive_service.py tests/unit/test_policy.py tests/unit/test_config_env.py -q` → 再 `stress/stress.py`
- 若拆得更细，建议拆两刀：`fix(audit):` 跨进程串行化 + `audited()`（`core/audit.py` + 调用方），`fix(archive/notes):` 锁内复检与路径/分区拒绝。但两者在测试上耦合（`test_archive_service.py` 同时覆盖），拆开会让中间态测试红。

### A3 — `3767405` fix(index): restore term-frequency signal and cut per-query waste

- 文件（6 个）：`src/secondbrain_mcp/index/{__init__,embed,indexer,schema,searcher,text}.py`
- 建议保持不变。混合了两件事——检索质量（tf、df、按语言对的下限、整篇 token 门）与性能（DDL 消除、三次扫描合并、按答案规模读）——但在文件层面无法干净切开：`searcher.py` 同一处同时承载两者。
- 门禁：`pytest tests/unit/test_index.py tests/unit/test_semantic_gates.py tests/unit/test_numpy_optional.py -q` + `bench/scale.py --quick`（对比 `bench/scale-report.md` 的基线，确认无回退）

### A4 — `2e5ca34` fix: make the tool surface match what it promises

- 文件（10 个）：`eval/cases-dev.json`、`eval/gate.py`、`src/secondbrain_mcp/__init__.py`、`src/secondbrain_mcp/adapters/{cli,healthcheck,mcp_stdio}.py`、`src/secondbrain_mcp/eval/{build_cases,run,shadow}.py`、`src/secondbrain_mcp/tools/registry.py`
- 建议保持不变。内容偏杂（第 14 个工具、schema 服务端校验、`dry_run` 默认翻转、评测效度、healthcheck 退出码、v1 facade 清空），但都属于「让对外承诺与实现对得上」这一句。
- 门禁：`pytest -q` 全量 + `healthcheck` + 再生成用例 diff
- **行为变更提示**（写进发布说明已在 `docs/release-notes-draft.md` 的体验节）：`archive` / `restore` 的 `dry_run` 默认从 `false` 变为 `true`；包级 `__all__` 变空。

### A5 — `2ea175c` test: extend the regression suite and CI for this series of fixes

- 文件（5 个）：`.github/workflows/ci.yml`、`tests/e2e/test_mcp_wire.py`、`tests/unit/{test_index,test_policy,test_tools_v2}.py`
- 建议保持不变。
- 门禁：`pytest -q`；CI 本身无法本地验证，推送后看首个 run。

### A6 — `41ab5c4` test: add the suites the coverage audit found missing

- 文件（7 个，全新）：`tests/unit/{test_archive_service,test_config_env,test_eval_harness,test_healthcheck_exit,test_numpy_optional,test_security_core,test_semantic_gates}.py`
- 建议保持不变。
- 门禁：`pytest -q`

### A7 — `0a64f5e` docs: bring the documentation back in line with the code

- 文件（9 个）：`.gitignore`、`README.md`、`docs/{architecture,behavior-inventory,evaluation,migration,roadmap,threat-model}.md`、`pyproject.toml`
- 建议保持不变。注意 `pyproject.toml` 的实质变更在这里：`mcp>=1.2,<3` → `mcp>=2,<3`，以及 `norecursedirs` 从 `["legacy"]` 改为 `[".venv", ".git"]`。
- 已知瑕疵：此提交里的 `docs/threat-model.md:62` 写入了 serving venv 的本机绝对路径。清理已在工作区完成但未提交（见 B3），因此推送后该路径仍会出现在 `0a64f5e` 里，需要一个后续提交把它删掉——不改写 A7 是为了避免重写历史。
- 门禁：`pytest -q`（依赖 pin 变更后必须重装验证：`pip install -e ".[dev,semantic]"`）+ `pip-audit` 复核

### A8 — `c7fb7bb` test(tooling): benchmark, scale, stress and packaging gates

- 文件（5 个，全新）：`bench/bench.py`、`bench/scale-report.md`、`bench/scale.py`、`packaging/smoke.py`、`stress/stress.py`
- 建议保持不变。注意 `bench/scale-report.md` 在此提交里，而工作区已有一个未提交的规模曲线重跑覆盖了它（见 B2）——推送顺序上，A8 推完再决定 B2。`bench/scale.py` 的用法示例与 `stress/stress.py` 文档字符串里的本机路径同样在工作区清理了（见 B3）。
- 门禁：`stress/stress.py`（本次实跑 10/10 通过）+ `packaging/smoke.py`（本次实跑 6/6 通过，12.2s）

### A9 — 推送

```bash
git -C secondbrain-mcp push origin main
```

推送后立刻看首个 CI run：`test`（阻塞）、`semantic-eval`（非阻塞）、`dep-audit`（非阻塞）。三者语义不同，绿 `test` 不等于向量通道健康——这一点已写进 README 与 `docs/evaluation.md`。

---

## 第二部分（B）：真正未提交的内容

### B1 — `uv.lock`（未跟踪，519,216 字节）

- 现状：`git check-ignore -v uv.lock` exit 1 → **未被忽略**，会以未跟踪状态一直被 `git status` 列出。
- 需要先决策（见「待用户决策」第 5 条）：入库还是加入 `.gitignore`。若入库：

```bash
git add uv.lock
git commit -m "chore: commit the resolved dependency lockfile"
```

- 门禁：`pytest -q`；确认锁文件与 `pyproject.toml` 的 `mcp>=2,<3` 一致（`uv lock --check`）。

### B2 — `bench/scale-report.md` 的规模曲线重跑（已修改，未提交）

工作区原先把已提交的「200/1000 两档、单次、`--quick`」报告替换成了一份**单档**报告，不能提交。两个原因：

1. 它把两档曲线换成一档，`Scaling ratios` 表因此变成 `_no pair of successful tiers to compare_`——比原报告**信息更少**，重塑幂与 p95 幂两个关键指标全丢了。
2. 那份报告的命令是 `--tiers 200 --tiers 1000 --repeats 1`，而脚本对重复的 `--tiers` 是**覆盖**而非累积（`bench/scale.py:1068-1077`，每次走到都执行 `tiers = [...]`），实跑结果 `tier sizes: [1000]` —— 只跑了 1000 档，200 档被静默吞掉。

**已按正确形式重跑**，工作区现在的报告是三档、3 次重复：

```
$ .venv/Scripts/python.exe bench/scale.py --tiers 200,1000,10000 --repeats 3
（231.5s，exit 0）
$ grep -c "no pair of successful tiers" bench/scale-report.md
0
```

报告里 `tier sizes: [200, 1000, 10000]`，`Scaling ratios` 有 `200 -> 1000` 与 `1000 -> 10000` 两行，无本机绝对路径。可直接提交：

```bash
git add bench/scale-report.md
git commit -m "test(bench): extend the scale curve to 10000 notes with repeats"
```

注意 `--tiers` 的正确写法是逗号分隔（`bench/scale.py:1073` 按 `,` 切分）。写成 `--tiers 200 --tiers 1000 --tiers 10000` 会得到**只有 10000 档**的报告，门禁随即失败。若中途需要还原：`git checkout -- bench/scale-report.md`。

门禁：`Scaling ratios` 表至少有 200→1000 与 1000→10000 两行；`grep -nE "Obsidian|E:/" bench/scale-report.md` 无输出。

### B3 — 本轮热路径改动（schema / searcher / indexer + 测试）

这一批是第一版本文档整份遗漏的：工作区有、HEAD 没有，且它的测试文件还没入库。**必须与 B2 分开、且先于 B2 或与之同批提交**——`bench/scale.py` 的曲线跑在这批改动之上。

- `src/secondbrain_mcp/index/schema.py`：**不**在 `initialize()` 里建覆盖索引（见下），新增 `ensure_write_path_indexes()` 由写路径调用。
- `src/secondbrain_mcp/index/indexer.py`：`rebuild()` 在写完 postings 后调用 `ensure_write_path_indexes()`。rebuild 是本仓库唯一预期会拿 SQLite writer 的路径（registry 在 `index-rebuild` 锁下驱动它），所以建索引必然需要的表扫描放在这里不会与并发读抢锁。
- `src/secondbrain_mcp/index/searcher.py`：`stem_of()` + 两个身份字段 memo（`_struct_text_key` / `_struct_stem_key` / `_struct_memos`），按 `(PRAGMA schema_version, generation)` 失效。
- `tests/unit/test_search_hot_path.py`（**未跟踪**，第一版 A1–A8 / B1–B2 都没有它）：7 个测试，锁死 stem 与 pathlib 的等价性、覆盖索引的查询计划、**`initialize()` 不得建索引**（读时写）、memo 在 force rebuild 与增量重建后的失效、私有区不可达。

第一版方案最危险的地方是它把这几处改动与测试拆成「不在任何一轮」：按 A1–A8「建议保持不变」+ B1/B2 逐条执行，覆盖索引与两个 memo 会在没有任何测试 pin 的情况下入库。

**这一版修掉的问题**（第一版工作区的实现有一个 Major 缺陷）：

- 第一版把 `CREATE INDEX IF NOT EXISTS idx_postings_term_chunk` 放在 `initialize()` 的 `executescript` 里。`initialize()` 在**每个查询路径**上运行（`searcher.py:281`、`schema.py:223` 的 `status()`），所以对升级前的旧库而言，**首次查询**会在读路径里建索引。实测：索引已存在时是 no-op（空表 1.7–2.6ms，5 次取样）；索引缺失且有并发写事务时，`Searcher.search()` 跑满 5000ms `busy_timeout` 后抛 `sqlite3.OperationalError: database is locked`（实测 5549ms 后失败）。该异常在 `registry.py:237` 的 `searcher.search()` 处无捕获，`mcp_stdio.py:160` 只捕 `GatewayError`，于是逃成 SDK 的不透明「Error executing tool」——正是发行说明第 12 条声称已经修掉的缺陷形状。
  现在的形状：`initialize()` 只做 `CREATE TABLE IF NOT EXISTS`（对已存在的库是 no-op 且不写页），索引由 `Indexer.rebuild()` 建。旧库在重建前仍能用 `idx_postings_term` 正确回答，只是慢。
- 第一版 `schema.py` 注释里的性能数字（`44.1 -> 5.4 ms`、`p50 215 -> 133 ms`）在仓库里找不到任何可复现的来源：`bench/scale.py` 只记录整条查询的 p50/p95，没有语句级计时；`bench/scale-report.md` 也没有这两个字段。按 DoD「无『看起来对』的未验证断言」，这些数字已从代码注释里删除，只保留查询计划层面的理由（由 `test_postings_have_a_covering_index_for_the_phase1_fetch` 断言）。

提交顺序建议：

```bash
git add src/secondbrain_mcp/index/indexer.py src/secondbrain_mcp/index/schema.py \
        src/secondbrain_mcp/index/searcher.py tests/unit/test_search_hot_path.py
git commit -m "perf(index): memoize identity keys and build the covering index on the write path"
```

门禁：

```bash
.venv/Scripts/python.exe -m pytest tests/unit/test_search_hot_path.py -q
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m ruff check .
```

### B4 — 已提交文件里的本机路径清理（工作区已改，未提交）

工作区把**四个**已提交文件里的个人路径换成了中性表述，**它们都不在 A7/A8 的「保持不变」清单里**，必须单独提交：

| 文件 | 提交 | 原内容 |
|---|---|---|
| `docs/threat-model.md:62` | `0a64f5e` | serving venv 的绝对路径 |
| `bench/scale.py:48` | `c7fb7bb` | `--model-cache` 示例里的模型缓存绝对路径 |
| `stress/stress.py:12` | `c7fb7bb` | 文档字符串里的真实 vault 路径 |
| `eval/gate.py:21` | `2e5ca34` | 同上（「live vault at …」） |

注意 `eval/gate.py` 的提交是 `2e5ca34`（A4），同样标记「建议保持不变」。

```bash
git add docs/threat-model.md bench/scale.py stress/stress.py eval/gate.py
git commit -m "docs: drop host-specific absolute paths from shipped docstrings"
```

门禁：`grep -rnE "[A-Za-z]:[/\\\\](Users|Obsidian|Runtime)" --include=*.py --include=*.md . | grep -v .venv` 无输出（即不再出现本机绝对路径）；`pytest -q` 与 `ruff check .` 全绿。

### B5 — 两个未跟踪的 TLS 根 CA 转储（`_subjects.txt`、`site-packages_subjects.txt`）

两个文件未被 `.gitignore` 覆盖（修改前 `git check-ignore -v _subjects.txt site-packages_subjects.txt` → exit 1），`git add -A` 会把它们扫进发布。内容经核查不敏感（openssl 导出的公开根 CA 主题串），但仓库里没有任何脚本产出它们，像是依赖证书链审计时的临时转储。已加入 `.gitignore`（见工作区改动），保留在磁盘上不影响任何门禁。

修改后核对：`git check-ignore -v _subjects.txt site-packages_subjects.txt` → exit 0，两条命中 `.gitignore:51` / `:52`。

```bash
git add .gitignore
git commit -m "chore: ignore scratch TLS certificate dumps"
```

---

## 待用户决策

以下五项**不能**由发布准备流程单方面决定。

### 1. 推送策略：原样推送 8 个提交，还是 squash 重组成新序列？

现状是 8 个已提交、未推送的提交，文件集互不重叠、主题清楚。任务描述的「按主题分组成 6–10 个提交」在当前状态下没有需要做的事——除非目标是**重写历史**。重写需要 `git reset --soft origin/main`，会改变已生成的提交 SHA（`docs/roadmap.md` 等方式虽有引用提交主题但无 SHA，风险可控，但仍是不可逆动作）。

- 建议：**原样推送**（第一部分 A）。主题分界已经达到目标。
- 若确要重组：请明确，并确认这些提交从未被任何人拉取过（`origin/main` 仍是 `9a2c2d7`，8 个提交均只在本地，这一点成立）。已核对 `docs/` 中没有任何文件引用提交 SHA，重写历史的内部引用风险为零。

### 2. 依赖升级：pillow 13.0.0 / filelock 4.2.1 / certifi 2026.10.19

`docs/threat-model.md:66-73` 记录的最新一次带外审计（2026-10-24）：

- serving venv：41 findings / 3 个包 —— `certifi 2026.7.22`（PYSEC-2026-4320 → 2026.10.19）、`pillow 12.3.0`（37 IDs → 13.0.0）、`filelock 3.32.2`（3 CVE → 4.2.1）
- `.venv`：38 findings / 2 个包 —— `certifi 2026.10.18 → 2026.10.19`、`pillow 12.3.0 → 13.0.0`
- `filelock` 与 `pillow` 经 `fastembed` 传入，`certifi` 经 HTTP 栈传入；都**不是**直接依赖，`pyproject.toml` 里没有它们。
- 文档当前措辞：「every finding has a fix version and upgrades are pending an owner decision」。`dep-audit` job 是 `continue-on-error` 的，所以升级与否不影响 CI 绿。

决策点：是否在本次发布前升级？升级意味着给这三个间接依赖加显式 floor 或约束，并重跑 serving venv 的带外审计。若推迟，`threat-model.md` 的措辞已经如实写明了「分诊而非不存在」，可以维持现状发布。

### 3. 多语嵌入模型

`docs/evaluation.md:196-212` 与 `docs/roadmap.md:34` 记录：剩余 3 条 en→zh 探针**已实测为模型层缺陷**，不是校准问题——三组实验（方向分叉 floor 0.36、跨语言票权、标题拼入嵌入面）全部「放进更多噪声」，正确笔记 cos 实测 0.37–0.40 且模型自身排序里有 3–4 篇同库错误笔记在前。文档结论是「唯一切实路径是换多语嵌入模型（资源取舍，需用户决策）」。

决策点：换（`intfloat/multilingual-e5-large` 或同类）意味着一轮完整重嵌、模型体积与推理成本上升、`semantic_floor` 需重新标定、`test_index.py` 里已有一条以此为名的对照实验用例。不换则这 3 条探针继续 miss，且已在文档中如实记录。

### 4. 检索 SLO

**现状：仓库里没有任何检索延迟 SLO 的定义。** 已核对：`docs/` 与 `README.md` 里没有 SLO 或预算条目，`bench/*.md` 只有实测数值没有阈值；`bench/scale.py` 有 600 秒的运行预算，`eval/gate.py` 与 `stress/stress.py` 有 3 分钟脚本预算——都是**测试脚本的执行预算**，不是产品 SLO。

现有可用的基线数字（工作区 `bench/scale-report.md`，词法、本机、3 次重复取中位数）：

| notes | p50 | p95 |
|---:|---:|---:|
| 200 | 4.2 ms | 5.6 ms |
| 1000 | 12.1 ms | 24.0 ms |
| 10000 | 105.7 ms | 189.8 ms |

决策点：要不要在本发布里把某个数字写成 SLO？若要，建议形式为「词法模式下，≤1000 篇时 search p95 ≤ 50 ms」，并接入 `bench/scale.py` 作为可失败门禁——但要先决定目标规模（README 与路线图都说目标「数千篇」，`scale.py` 默认到 1000，10k 档是手工跑的）。**在此之前，发布说明里不应出现 SLO 一词；`docs/release-notes-draft.md` 只报实测值，不承诺阈值。**

### 5. `uv.lock` 去留

`uv.lock`（519KB）已生成但未跟踪、也未被忽略。二选一：入库（可复现构建，`packaging/smoke.py` 已经在用 `uv build`）或写进 `.gitignore`（保持「只用 pyproject 声明」的取向，与当前 CI 从 `pyproject` 现解析的行为一致）。这不是我能替你定的项目取向。
