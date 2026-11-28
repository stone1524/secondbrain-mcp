# 发布说明草稿 —— v0.3（AI 提效与图谱检索）

> 状态：**草稿**。本文件前半部（v0.2.0 部分）为历史核对记录；文末「v0.3 第二批」覆盖 2026-11-21 的 P0/P1 闭环改动。

## v0.3.1（启动预热、空结果解释、列表性能、CLI 崩溃，2026-11-28）

四项手术式改动，均为先 RED 后 GREEN；工具输入/输出契约（`contracts/responses.py` 字段集与枚举值）**零改动**。

1. **嵌入模型线程安全加载 + 启动预热**：`FastEmbedEmbedder._ensure_model` 原先无锁，预热线程与首个查询（或并发查询）会各建一份 ONNX 会话——双倍峰值内存与加载时间。新增 `threading.Lock` + 双重检查：稳态路径仍无锁，首次加载恰好一次；`degraded_reason` 的粘性语义不变（失败不重试，重抛同一 `EmbedderUnavailable`）。新增 `FastEmbedEmbedder.prewarm() -> bool`（成功 True，失败 False 且置 `degraded_reason`，永不抛）。`mcp_stdio.main()` 在注册完工具后启动守护线程 `sb-embed-prewarm`，把 ONNX 加载从首个 hybrid 查询挪到协议启动期；开关 `SB_RAG_PREWARM`（默认 `1`，`core.config.Settings.prewarm`）。纯词法/已降级 embedder 没有可加载的模型，不启线程；线程体吞掉一切异常，启动既不被阻塞也不会被打断。`build_registry` 的 `(tools, settings)` 签名保持不变，embedder 由内部姊妹函数 `_build_registry` 带出。
2. **结构化过滤查询的空结果解释**：`query=''` 加任意结构化过滤时根本不跑关键词/向量检索，`empty_reason.detail` 却仍说「No keyword matches. Semantic ranking is disabled...」，把调用者引向重写一个他从未写过的查询。现在如实说明「No notes matched the structured filters」并逐项列出生效的过滤条件（`tags=[...], status=...`），建议改为放宽/移除过滤、用 `note_list(include_tags=true)` 核对标签拼写、`include_archive=true` 搜归档；归档范围提示保留。`reason` 仍为 `no_match_in_scope`（枚举不变），关键词未命中的措辞不变。
3. **`note_list` 列表性能**：4.8k 篇 Windows vault 上 `NotePath.from_disk` 对每个文件都 `Path(root).resolve()`，占 `note_list` 墙钟 70%。`core/policy.py` 新增模块级 `functools.lru_cache(maxsize=16)` 的 `_resolved_root()` 只缓存**根**的解析（仍不 import 包内任何东西）；**每文件 `resolve()` 保留**——那是 symlink/junction 逃逸防线，缓存它会让containment 取决于文件首次被看到的时间。`NoteService.list` 仍走 `NotePath.from_disk`（现有测试 monkeypatch 的正是该符号）。
4. **CLI `tools` 命令崩溃**：`tool_manifest` 返回 JSON **list**，共享尾部却对它调用 `payload.get("isError")`，于是清单已经打到 stdout 之后抛 `AttributeError: 'list' object has no attribute 'get'`。改为非 dict 视为成功，退出码 0。

## v0.3 第二批（P0/P1 性能与提效闭环，2026-11-21）

全部改动均先 RED 后 GREEN（新增 41 条测试），全量 `pytest -q` 398 passed / 2 skipped，`ruff` 零告警：

### 复审结果与修复（2026-11-22，写审分离）

独立聚焦复审（四个高风险面：隐私四层 / 定向重建与回填 / move 修复 / 标记接线）结论：**0 Critical / 2 Major / 5 Minor**。核对通过项含：backfill 对私有路径只写空 meta 绝不读内容；rebuild_paths 双 marker 双序收敛；三条老 move 路径行为不变；批量 patch 锁内复验；行号锚点三方一致。

**已修（`6124ddf`，全量回归 401 passed）**：
- **Major-1** `graph.py` `resolve_note_links_from_vault` SQLite 快路径漏检 per-path marker（只查时间戳 marker 且硬编码字面量）——note_patch 后立刻 `include_links=true` 会拿到改动前的旧双链数据。补双 marker 常量检查。
- **Major-2** `load_tags_map` 无 `read_allowed` 过滤（全族唯一缺防御纵深的 loader）。补拒绝。
- **Minor-2** `_ensure_index` 返回 note 改为按锁内实际执行的臂（acted），pending+meta_missing 并存时不再错报。
- **Minor-5** 同文件非纯大小写拼写（8.3 短名等）从静默 no-op「成功」改为显式 INVALID_ARGUMENTS 拒绝。

**已评估不改（记录在案）**：Minor-1 rmtree 竞态窗口（丢 marker=丢增量不丢数据，best-effort 语义一致）；Minor-3 `_SUCCESS_INDEX_NOTES` 字符串匹配（与返回值同源常量，构造上不可能漂移，后果仅为多开一个连接）；Minor-4 `_enrich_search_hits` 防御检查（前批已由自检修复落地，与复审建议一致）。

1. **`document_meta` 全链路快路径**：`note_list` 标签聚合、`search(include_content=true)` 的元数据复用、六类结构化/反链过滤全部查 SQLite，0 磁盘扫描；`Searcher._meta_rows` 按 `(schema_version, generation)` 同代缓存，同代重复过滤 0 SQL 全表扫描（测试以 SQLite trace 钉死）。
2. **`include_content` 长度护栏**：单篇正文截断至 50k 字符并显式标记 `content_truncated`；`content_hash` 始终为全文摘要，写操作零额外往返。
3. **旧库升级臂**：`_probe_index_health` 检出 active 文档多于 `document_meta` 行时（表存在前的旧库），`Indexer.backfill_document_meta` 仅补元数据——不重分块、不重嵌入——并在 `index_note` 中显式说明。
4. **路径级增量脏标记**：`note_create/append/patch/meta/move` 只写受影响路径的 per-path 标记（O_CREAT|O_EXCL 独立文件，多进程无交错）；写后首次 `search` 走 `Indexer.rebuild_paths` 只重建变更文件，免除全库 `os.walk`（测试钉死 `_walk` 调用数为 0）；preview 不再标记；锁被占用时如实返回部分结果并保留标记。
5. **`note_move` 大小写重命名三重缺陷修复**：`exists()` 预检误拒 → 同文件放行；双锁自死锁 → 同文件仅锁源；`NotePath.parse` 把目标解析回旧拼写导致 `os.replace` 自替换空操作 → 用调用者拼写做 rename 并从磁盘重派生 `destination`。
6. **`note_read(outline_only=true)`**：~50 Token 返回标题树（含每节字数）与全文 hash，与 `section` 互斥显式拒绝。
7. **摘录命中词居中**：长 chunk 的 `excerpt` 以首个命中词开窗（>600 字符处命中才移动窗口，浅命中保持头部不变）。
8. **工程卫生**：新增仓内 `AGENTS.md`（分层铁律、行号锚点表、venv 同步命令、A0 门禁）；删除死代码 `_index_is_stale`；`registry` 内 `note_service` 去遮蔽重命名（`notes` 参数不再需要 `**kw` hack）。

---

## 以下为 v0.2.0 历史核对记录



> 状态：**草稿，未发布**。本文件由发布准备流程生成，内容全部来自对仓库历史与代码的只读核对。
>
> 覆盖范围：`origin/main..HEAD`（8 个提交 / 67 个文件 / +8235 −2894 行）**加上本轮尚未提交的改动**（热路径优化，见「性能」第 9 条）。
> 上一个发布点是 tag `v0.1`（`e6946c0`，2026-09-19），已确认是 HEAD 的祖先；
> 上一个远端提交是 `origin/main`（`9a2c2d7`，2026-10-20）。

## 关于「未提交」的前提

任务说明称五轮改动「全部未提交」。五轮的改动确实已经提交，但**工作区另有一批未提交的改动**（第 6 轮：词法热路径），第一版本文件整份漏掉了它。以实际仓库状态为准：

```
$ git -C secondbrain-mcp status --short
 M .gitignore
 M bench/scale-report.md
 M bench/scale.py
 M docs/threat-model.md
 M eval/gate.py
 M src/secondbrain_mcp/index/indexer.py
 M src/secondbrain_mcp/index/schema.py
 M src/secondbrain_mcp/index/searcher.py
 M stress/stress.py
?? docs/commit-plan.md
?? docs/release-notes-draft.md
?? tests/unit/test_search_hot_path.py
?? uv.lock

$ git -C secondbrain-mcp diff HEAD --stat
 .gitignore                            |   4 ++
 bench/scale-report.md                 |  22 ++++---
 bench/scale.py                        |   2 +-
 docs/threat-model.md                  |   2 +-
 eval/gate.py                          |   2 +-
 src/secondbrain_mcp/index/indexer.py  |  14 ++++-
 src/secondbrain_mcp/index/schema.py   |  27 +++++++++
 src/secondbrain_mcp/index/searcher.py | 110 ++++++++++++++++++++++++++++++++--
 stress/stress.py                      |   2 +-
 9 files changed, 162 insertions(+), 23 deletions(-)
```

`_subjects.txt` / `site-packages_subjects.txt` 曾以未跟踪状态出现在 `git status` 里，已加入 `.gitignore`（`git check-ignore -v` 现命中 `.gitignore:51/52`），因此不再出现在上面的清单中。

所以本文按「待推送的 v0.2.0 变更集」来写，其中本轮的部分只有四块：性能第 9、10 条（热路径 memo 与覆盖索引，`schema.py` / `searcher.py` / `indexer.py` + 新测试）、`bench/scale-report.md` 的规模曲线重跑、四处本机绝对路径的清理（`docs/threat-model.md`、`bench/scale.py`、`stress/stress.py`、`eval/gate.py`），以及把它们都忽略掉的 `.gitignore` 两行。

五轮与 8 个提交的对应关系（提交文件集互不重叠，并集恰为 67 个文件，已核对）：

| 轮次 | 提交 | 主题 |
|---|---|---|
| 第 1 轮 | `789303a` `c9eff5c` | 退役 v1 模块树；修复三份审计查出的写安全与审计缺口 |
| 第 2 轮 | `3767405` | 索引与检索：恢复词频信号，削减每次查询的浪费 |
| 第 3 轮 | `2e5ca34` | 工具面与承诺对齐（含评测效度） |
| 第 4 轮 | `2ea175c` `41ab5c4` | 回归测试扩充 + 补齐覆盖审计缺口 + CI |
| 第 5 轮 | `0a64f5e` `c7fb7bb` | 文档对齐；基准/规模/压测/打包四类工具链门禁 |
| 第 6 轮（未提交） | — | 词法热路径：stem 直算 + 两个身份字段 memo + 覆盖索引挪到写路径 |

---

## 安全修复

以下每条都是行为变更，可对照代码逐条核对。

### 写安全

1. **`note_move` 的目标路径竞态被关掉。** 旧实现只在锁外检查目标不存在，随后 `os.replace`——并发写入者若在该窗口创建目标，会被静默覆盖。移动没有回滚清单，这是不可恢复的丢失。现在两个端点同时加锁，并在锁内复验目标（`src/secondbrain_mcp/services/notes.py:499`）。

2. **归档的目标存在性在锁内复检。** 规划阶段的检查跑在任何锁之前，`os.replace` 会静默覆盖并发创建的文件（`src/secondbrain_mcp/services/archive.py:214`）。

3. **restore 的「原路径被占用」检查移入锁内。** 与归档同型的窗口，现在对 `original.absolute.exists()` 的复检与移动同锁（`src/secondbrain_mcp/services/archive.py:364`）。

4. **审计链不再可能分叉。** 旧实现用构造时缓存的 `_last_hash` 串联，两个写入进程各自从同一个旧值续链，`verify()` 之后会把每一条真实记录报成篡改。现在在跨进程 `FileLock`（`audit-append`，5 秒重试 + 指数退避）内重新读取前序哈希（`src/secondbrain_mcp/core/audit.py:56`、`_APPEND_RETRY_SECONDS`）。

5. **被拒绝的写入现在一定留痕。** 新增 `audited()` 上下文管理器，进入记 `intent`、退出记唯一一条 `outcome`（成功 / `GatewayError` / `LOCK_BUSY` / `INTERNAL` 全覆盖）。此前各服务方法手写这两行，拒绝路径漂移成了「被拒的写与从未发生的调用无法区分」（`src/secondbrain_mcp/core/audit.py:182`）。

6. **成功路径上的审计写失败不再被吞掉。** 旧代码用 `sys.exc_info()[0] is None` 判断是否在异常传播中，但该判断在 handler 内部求值，`exc_info` 永不为 `None`——传播分支是死代码，成功路径的审计写失败被静默吞没。现在由显式传入的 `body_failed` 决定（`src/secondbrain_mcp/core/audit.py` `_record_outcome`）。

7. **`apply_frontmatter` 的替换模板注入已修。** 旧代码把调用方可控的值当作 `re.sub` 的模板字符串，`research\crypto` 触发 `re.error`，`a\1` 会写入控制字符。改为函数式替换，值一律字面量（`src/secondbrain_mcp/services/notes.py:641`）。

### 隐私分区

8. **私有区拒绝统一为 `PRIVATE_DENY`，且分区判定先于存在性。** 归档/恢复此前抛 `PathDenied("Path is outside the permitted area")`，或先报「找不到」——后者会顺带确认文件是否存在。现在与 `note_read` 同一稳定错误码（`src/secondbrain_mcp/services/archive.py:302`、`:467`）。

9. **Win32 尾点/尾空格路径段一律拒绝。** `95_Private./x.md` 在前缀尚未存在时，`resolve()` 无法规范化，分区判定看到的是 `95_private.`（判为 STANDARD），而 Windows 一旦落盘就会剥掉点号，写进真正的私有目录。解析器与清单校验两侧同时拒绝（`src/secondbrain_mcp/core/policy.py:162` `_has_unaddressable_segment`）。

10. **归档目录名从配置变成策略常量。** `98_Archive` 的字面量移到 `core/policy.py:55` 作为单一来源；`SB_ARCHIVE_DIRNAME` 若折叠后不等于它，启动即 `ConfigError`（`src/secondbrain_mcp/core/config.py:140`）。改名会让归档内容绕过「历史不进默认答案」不变量。

### 参数与工具面

11. **声明的 schema 现在真的被校验。** `enum` / `minimum` / `maximum` / 类型此前只写在 `tool_manifest` 里从未执行：`mode:"fuzzy"` 被当成词法静默处理，越界 limit 直接放行。现在 wire 路径与进程内 `dispatch()` 走同一套 `validate_arguments`，未知字段也直接 `INVALID_ARGUMENTS`（`src/secondbrain_mcp/tools/registry.py:613`）。

12. **`index_rebuild` 与惰性重建共用同一把锁。** 此前两个客户端同时重建会撞上 SQLite writer，抛出的 `sqlite3.OperationalError` 不是 `GatewayError`，到客户端只剩 SDK 的「Error executing tool」。现在返回 `LOCK_BUSY` + 重试提示（`src/secondbrain_mcp/tools/registry.py:587`）。

13. **v1 模块树整棵删除，包级 `__all__` 清空。** 删掉 8 个 v1 模块（`server.py` / `tools.py` / `retrieval.py` / `hashing.py` / `locking.py` / `paths.py` / `archive.py` / `audit.py`）及 9 个对应测试文件。理由写在 `src/secondbrain_mcp/__init__.py`：v1 的 `Archiver` 先移动后写清单、v1 的 `FileLock` 无持有者令牌、v1 的 `AuditLog` 写不进链的 JSONL——把它们当作包级公开 API 导出，等于宣传对象并不具备的安全属性。

## 性能

以下均为可测量的行为变更，不是代码风格。

1. **每次查询都写盘的 DDL 已消除。** `initialize()` 在每个查询路径上运行（`Searcher.search` 与 `status()` 都以它开始），旧代码无条件 `INSERT OR REPLACE` + `commit`，把每次读变成写事务：WAL 抖动，并与并发重建抢锁。现在只有戳缺失或过期才写（`src/secondbrain_mcp/index/schema.py` 的 `initialize()` 末尾，注释「Write the stamp only when it is missing or stale」）。

2. **每次查询三次全表扫描合并为一次，并加缓存。** 文档数、散文平均长度、每篇正文长度、每篇 token 总量现在由一次 `GROUP BY` 得出，按 `(PRAGMA schema_version, generation)` 缓存（`src/secondbrain_mcp/index/searcher.py` `_corpus_stats`）。缓存键必须带 `schema_version`：`generation` 不单调——`initialize(force=True)` 会 DROP 掉 meta 表让计数器从 1 重来。

3. **`df` 不再走第二条三表 `DISTINCT` join。** 由已取回的 postings + `chunk_by_id` 推导（chunk→path 是函数），语义等价（`searcher.py:393`）。

4. **分区判定每篇笔记一次，而非每条 posting 一次。** 此前一次查询要把同一个 zone walk 跑上千遍（`searcher.py` `verdicts`）。

5. **语义通道的两处全库读改为按答案规模读。** chunk→path 映射直接取自向量缓存；`content` 列只对 ≤`CANDIDATE_LIMIT` 的 chunk 用一条有界 `IN (...)` 取（此前每次查询扫两遍整张 active 表）。

6. **两处热点标量计算降级为 C 层。** `phrase_key` 从逐字符生成器改为一条 `[\W_]+` 正则（`searcher.py:93`）；BM25 的 `idf` 从 `np.log` 改为 `math.log`——参数是标量，numpy 在这里只带来导入成本。

7. **索引构建不再把整个变更集读进内存。** `pending` 只留路径与索引判定，正文在轮到该文件时才读（`src/secondbrain_mcp/index/indexer.py:174`、`:218`）。首次构建或 `--force` 重建时，这等于把整个 vault 常驻内存。

8. **审计记录从 O(日志大小) 降为有界尾部读。** `_read_last_hash` 改为从文件尾倒着读 4096 字节窗口、仅在文件尾撕裂时倍增窗口（`src/secondbrain_mcp/core/audit.py:56`）。

9. **（本轮，未提交）词法路径的身份字段按键缓存，且不再每次查询构造 `Path`。** 打分循环里每个候选笔记都要算三样东西——文档标题、文件 stem、分节标题的 `phrase_key`——而它们是**索引的属性，不是查询的属性**，此前却在每次查询里对每条 posting 重算一遍。现在 `searcher.py` 里：

   - `stem_of()` 直接按 POSIX 规则切出 stem，不再为每篇笔记构造一个 `pathlib.PurePosixPath`；与 pathlib 的等价性由 `test_stem_of_matches_pathlib_on_every_path_shape` 逐形态钉死（`.bashrc`、`b.`、`a/b..md`、`a//b.md` 等 23 种）。
   - 两个 memo（`text` / `stem`）按 `(PRAGMA schema_version, generation)` 失效，与 `_stats_cache` 同一套键纪律：增量重建 bump generation；force 重建虽然让 generation 从 1 重来，但必然执行 DDL 从而 bump `schema_version`。memo 只缓存字符串键，**从不缓存分区判定**——私有区不可达由 `test_private_zone_is_still_unreachable_with_memoized_keys` 守着。

   这一条不附延迟数字：仓库里没有能复现语句级计时的工具（`bench/scale.py` 只记整条查询的 p50/p95）。

10. **（本轮，未提交）覆盖索引改由写路径建，不再在读路径建。** `postings` 的 phase-1 取数是 `SELECT chunk_id, term, tf FROM postings WHERE term IN (...)`，只索引 `(term)` 时每行还要回表取另外两列。新增 `(term, chunk_id, tf)` 覆盖索引后该取数可由索引独立完成（`test_postings_have_a_covering_index_for_the_phase1_fetch` 断言查询计划里出现 `COVERING INDEX`，与机器速度无关）。

    索引的**建立时机**是关键：`initialize()` 在每个查询路径上运行，所以 `CREATE INDEX` 若放在那里就是一次读时写——旧库升级后首次查询会扫表建 b-tree，撞上并发重建时跑满 `busy_timeout` 后抛 `sqlite3.OperationalError`，而该异常不是 `GatewayError`，客户端只看到 SDK 的「Error executing tool」。现在索引由 `Indexer.rebuild()`（已持 `index-rebuild` 锁）通过 `ensure_write_path_indexes()` 建立；`initialize()` 一行 DDL 都不多。这条不变式由 `test_initialize_does_not_build_the_covering_index` 钉住，测试里还断言旧库在重建前仍能用 `idx_postings_term` 正确回答。

**实测曲线**（工作区的 `bench/scale-report.md`，命令 `python.exe bench/scale.py --tiers 200,1000,10000 --repeats 3`，词法模式，231.5s）：

| notes | cold rebuild ms | ms/note | p50 ms | p95 ms | peak WS MB |
|---:|---:|---:|---:|---:|---:|
| 200 | 570 | 2.850 | 4.2 | 5.6 | 30.9 |
| 1000 | 3416 | 3.416 | 12.1 | 24.0 | 32.1 |
| 10000 | 58190 | 5.819 | 105.7 | 189.8 | 70.4 |

**查询延迟**随规模次线性（p95 幂 0.904 / 0.898），**冷重建**在 3 次重复下测得略超线性（重塑幂 1.112 / 1.231）——单次运行曾测得 0.989 / 1.155，差距在脚本注释所说的 ~1.5x 运行间波动范围内，不足以据此下结论。`--tiers` 必须用逗号分隔；写成重复的 `--tiers N` 会被覆盖成最后一档（`bench/scale.py:1068-1077`）。

## 检索质量

1. **词频信号恢复。** `tokenize()` 用 `set` 折掉重复，导致每个 term 的 `tf` 恒为 1，BM25 的分子退化成常数——`tf` 列是死重。新增不折重的 `_term_runs()` 供 `chunk_note` 计数，`tokenize()` 仍是折重集合供查询匹配（`src/secondbrain_mcp/index/text.py:48`）。

2. **`df` 按去重文档数计，不再按 posting 行数计。** 一篇被切成 k 个匹配分块的笔记会把 `df` 抬高 k 倍；`df > N` 时 Robertson-Sparck Jones idf 转负，最相关的多分块笔记沉到单分块噪音之下。

3. **语义下限按语言对校准。** 单一 0.55 是在同语言对上标定的；zh 调优的 `bge-small-zh-v1.5` 跨中英边界会系统性丢余弦。现在查询与候选分处 CJK/Latin 两侧时用 0.42（`semantic_floor_cross`，`src/secondbrain_mcp/index/searcher.py:169`、`:802`）。笔记的**语言身份由标题判定**（退而标题头、再退分块正文），所以双语清单笔记（`鸟种清单` 的拉丁学名节）留在中国笔记一侧。

4. **最小 token 门改按整篇笔记计量。** 分节清单笔记（`设备清单`：三节各 16–18 token）曾因每节都过不了线而整体对向量通道失明。现在「命中分块自身过线」或「全篇分块合计过线」任一即可；近空占位两者皆不过，仍被挡在外（`src/secondbrain_mcp/index/searcher.py:805`）。

5. **短语救援的长度门槛按文字系统区分。** 固定 ≥4 字符会把所有 2–3 字中文标题排除在救援之外；现在是拉丁 ≥4、含 CJK ≥2（`searcher.py:423`）。

6. **`90_Agent`（AUXILIARY）并入默认检索范围。** 实测它占真实 vault 19/44 篇文档，含全库密度最高的技术笔记——一条本想挡运维噪音的规则挡住了答案。现在只有 `98_Archive` 仍需显式请求。

7. **评测能真正测到向量通道了。** 机械生成的所有类目都把笔记标题原样嵌进查询，词法通道认出标题后向量永远无法翻盘，`semantic_rank1_wins` 结构性为 0。新增 15 条手写 `no_shared_term` 探针（与目标标题/stem/标题头零共享词，构建期机械校验，泄漏即构建失败）；`semantic win` 判定改为「词法 rank-1 不是它」；recall 门按标题派生类目口径化，探针由 semantic 门单独承担（`src/secondbrain_mcp/eval/run.py:82`、`src/secondbrain_mcp/eval/build_cases.py` `NO_SHARED_TERM_PROBES`）。

**本次核对时实跑读数**（`.venv/Scripts/python.exe -m secondbrain_mcp.eval.run --cases eval/cases-dev.json --report eval-report.json`，exit 0）：`recall_at_5 0.8372`、`recall_at_1 0.814`、`title_derived_recall_at_5 1.0`、`null_embedding_chunks 0`、`privacy_leakage 0`、`index_side_leak 0`、`semantic_rank1_wins` 为 `null`（词法模式不适用）。注意 headline recall 低于文档中记录的 0.930——那两个数不可直接比较：文档值是在 `--semantic` 下经 `eval/gate.py` 建全新索引读出的，本次是词法模式、且跑在既有索引上。

## 体积

1. **wheel 体积 100,380 字节**（`dist/secondbrain_mcp-0.2.0-py3-none-any.whl`，本次核对时 `packaging/smoke.py` 重新构建）。最大的四项是 `index/searcher.py` 43KB、`tools/registry.py` 30KB、`services/notes.py` 27KB、`services/archive.py` 22KB。

2. **词法模式安装不再需要 numpy。** numpy 从模块级导入改为仅在真正走向量路径时局部导入（`src/secondbrain_mcp/index/embed.py`、`searcher.py`）——`index/` 与 `searcher` 都坐在 stdio 入口的导入路径上，而 numpy 属于 `semantic` extra。纯词法安装现在能启动**并回答查询**。

3. **净删除 v1 模块树：−2386 行。** 同时 `pyproject.toml` 的 `norecursedirs` 从 `["legacy"]` 改为 `[".venv", ".git"]`。

4. **内存：索引构建不再随 vault 规模线性驻留**（见性能第 7 条）。

## 体验

1. **第 14 个工具 `archive_list_batches`。** 列出批次（状态、条目数、已恢复数），是 `restore()` 所需 `batch_id` 的发现路径——尤其在创建批次的那个会话已经结束之后（`src/secondbrain_mcp/tools/registry.py:570`）。

2. **`archive` / `restore` 的 `dry_run` 默认值改为 `true`。** 不传参就是规划、不落盘；要执行必须显式 `dry_run=false`。

3. **答案自带 vault 身份。** `search` / `note_read` / `index_status` / `archive_list_batches` 的返回都带 `vault_root` 与 `is_demo_vault`。`SB_VAULT_ROOT` 未设时会静默落到仓库内合成 demo vault，之前客户端拿到的是关于观鸟笔记的、看起来完全可信的答案，而返回体里没有任何标记说明这件事（`registry.py:205`）。

4. **静默降级有了原因字段。** 嵌入模型加载失败时回退词法，此前 `diagnostics.semantic_enabled` 说 false 而返回体承诺 `mode=hybrid`，两者矛盾却无解释。现在返回体带 `degraded_reason`（`registry.py:258`）。

5. **启动配置错误变成一行可执行提示。** 未捕获的 `ConfigError` 此前在协议启动前就以原始 traceback 死掉，MCP 客户端只看到流关闭。现在 stderr 一行、点名要修的变量、退出码 2（`src/secondbrain_mcp/adapters/mcp_stdio.py:103`）。

6. **默认 vault 路径按安装位置解析。** MCP 客户端用任意工作目录启动服务，cwd 相对的默认值会让每一个客户端启动即崩，而 README 又写着仓库内 demo vault（`src/secondbrain_mcp/core/config.py:96` `_bundled_demo_vault`）。

7. **归档前缀不再静默返回零。** 传 `paths=["98_Archive/..."]` 此前能过 scope 层，但归档行从未写入索引，结果是「允许了、但答零」。现在该前缀等同于 `include_archive`，并按需建归档行；`index_note` 也区分「索引过期（修复）」与「归档首次入库」（`registry.py:233`、`:153`）。

8. **`SB_RAG_MODEL_CACHE` / `SB_RAG_EMBED_BATCH` 真正接通。** 两个变量此前写在文档里却从未传给 `build_embedder`。

9. **`index_status` 的说明补上了惰性重建警告**——它会顺带重建过期索引，大库首次调用会慢。

10. **新增 `SB_SEMANTIC_FLOOR_CROSS` 等旋钮进 README 环境变量表。**

## 韧性

1. **索引写入时重读文件，并与归档器的竞态解耦。** 扫描与写入之间文件被归档移走，此前 `stat()` 的 `FileNotFoundError` 会中止整个循环并回滚本次全部已完成写入——包括嵌入已经跑完的文件。现在计 `vanished` 并继续（`src/secondbrain_mcp/index/indexer.py:218`）。

2. **评测拒绝毁掉线上索引。** 新增只读探针 `schema_is_current()`：版本不符时 `initialize()` 会走 DROP 重建路径，而「检查器毁掉被检查对象」正是评测曾静默清空服务索引的方式。评测现在直接拒跑（`src/secondbrain_mcp/index/schema.py:160`、`src/secondbrain_mcp/eval/run.py:401`）。空索引同样拒跑。

3. **评测报告带可复现的溯源。** `vault_root` + `cases_digest`（用例文件 SHA-256 前 16 位）+ `corpus_snapshot`（`src/secondbrain_mcp/eval/run.py:431`）。

4. **healthcheck 的退出码现在也管 live 段。** 契约段跑的是临时 vault，只有 live 段能证明服务中的索引能答。此前 live 段失败仍退出 0（`src/secondbrain_mcp/adapters/healthcheck.py:217` `live_checks_pass`）。契约段的归档/恢复检查也显式传 `dry_run: False`——否则两边都「通过」，而真实路径从未被走过。

5. **并发与崩溃一致性已被实测门禁覆盖**（`stress/stress.py`，本次核对 exit 0，10/10 通过）：3 进程 × 30 次混合写后审计链 `verify() == True`（264 条记录）、无残留锁文件（92 把退役进 `history/`）、`PRAGMA integrity_check = ok`、无孤儿移动、批次中途被杀后 40 条 pending 清单自洽且 5 条已移动全部回滚。

## 工具链

1. **`eval/gate.py`**——一条命令的检索门禁：在 `demo-vault` 的临时副本上建全新索引、跑全部 43 个用例，输出单行 JSON。退出码 0/1/2 严格区分「全过 / 门禁失败 / 指标不可信」。根目录被断言在系统 temp 之下，serving vault 绝不触碰。

2. **`bench/bench.py`** 与 **`bench/scale.py`**——前者测冷重建、词法/混合 p50/p95、入口导入耗时（1500 篇合成 vault）；后者测规模曲线与内存（分档、多次重复取中位数、ctypes 采峰值工作集）。

3. **`packaging/smoke.py`**——测用户真正装到的产物：`uv build` 出 wheel、临时 venv 装入、导入 adapter、以 `tools/list` 断言 14 个工具，最后一行 JSON，全过才 exit 0。

4. **`stress/stress.py`**——并发与崩溃一致性双支（见韧性第 5 条）。

5. **CI（`.github/workflows/ci.yml`）新增**：
   - `test` job：ruff + pytest（ubuntu/windows × 3.10/3.12）+ **再生成 `eval/cases-dev.json` 并 diff 提交版本**（用例文件不得滞后 policy 变更）+ 建 demo 索引 + 跑检索门禁 + 跑部署契约。
   - `semantic-eval` job：带模型缓存跑 `--semantic`，让 semantic 门与 null-vector 覆盖真实生效。**非阻塞**（缓存未命中要下 ~100MB 模型，不能让网络抖动卡住合并）。
   - `dep-audit` job：`pip-audit` 审 `.[dev,semantic]` 的当次解析结果。**非阻塞**，定位为分诊输入而非合并门禁。

6. **测试规模**：本次核对 `pytest` 收集 221 个（219 passed / 2 skipped / 37.97s）。7 个新测试模块补齐了覆盖审计指出的缺口：`test_security_core.py`、`test_archive_service.py`、`test_config_env.py`、`test_eval_harness.py`、`test_healthcheck_exit.py`、`test_numpy_optional.py`、`test_semantic_gates.py`。本轮另加 `tests/unit/test_search_hot_path.py`（7 个），全量因此是 **226 passed / 2 skipped**（33.44s 与 31.63s 两次实跑，见下方核对记录）。

---

## 发布前核对记录

以下命令在本次准备流程中**实跑过**（工作目录 `secondbrain-mcp/`，Python 取自 `.venv`）：

| 检查 | 命令 | 结果 |
|---|---|---|
| 用例文件与 policy 一致 | `python -m secondbrain_mcp.eval.build_cases --vault demo-vault --out eval/cases-dev.check.json` + `git diff --exit-code --no-index` | exit 0（43 案） |
| 建 demo 索引 | `python -m secondbrain_mcp.adapters.cli --vault demo-vault index` | 成功（generation 5） |
| 检索门禁 | `python -m secondbrain_mcp.eval.run --cases eval/cases-dev.json --report eval-report.json` | exit 0、`passed: true` |
| 部署契约 | `python -m secondbrain_mcp.adapters.healthcheck` | exit 0、`passed: true`、live 段三项全 true |
| 压测 | `python stress/stress.py` | exit 0、10/10 |
| 打包冒烟 | `python packaging/smoke.py` | exit 0、6/6 |
| Lint | `python -m ruff check .` | exit 0 |
| 全量测试 | `python -m pytest -q` | 226 passed, 2 skipped（两次实跑：33.44s / 31.63s） |
| 热路径测试（本轮） | `python -m pytest tests/unit/test_search_hot_path.py -q` | 7 passed |
| 读时 DDL 回归（本轮） | 见 `docs/commit-plan.md` B3 | 修前 `OperationalError: database is locked`（5549ms）；修后同一脚本 `err=None` |
| 规模曲线（本轮） | `python bench/scale.py --tiers 200,1000,10000 --repeats 3` | exit 0，231.5s，三档齐全，含 200→1000 与 1000→10000 两行 |

**未通过 / 未跑成**：

- `eval/gate.py` **未跑成**：exit 2，`BROKEN RUN: --model-cache missing and SB_RAG_MODEL_CACHE is unset`。本机没有 fastembed 模型缓存目录（`~/.cache/fastembed` 与 `~/AppData/Local/fastembed` 均不存在）。因此文档里 `recall@5 0.930 / semantic win 3` 那组数字**本次未复现**，发布说明中未作为本次核对结果引用。
- CI 未跑（本地核对，无远端执行）。

## 已知限制（继承自 v0.1，未在本变更集内改变）

- 审计链是防篡改可见，不是防篡改。本地进程可重写整条链。
- 读到的是读时刻的哈希；写路径会复验，所以丢失更新会被拒绝，但读可以返回已过期内容。
- 锁的过期是时间制（默认 5 分钟），是猜测值。
- `embed_state = FAILED` 每轮重试，永久损坏的模型会导致每轮重试而无退避。
- CI 不跑 `--semantic`（无模型缓存），向量通道在绿 CI 口径中为 uncovered。
- 覆盖索引（`idx_postings_term_chunk`）只在重建时建。升级前建的索引库在首次重建之前仍用旧的 `idx_postings_term`，结果正确但 phase-1 取数要回表——这是刻意取舍：把 `CREATE INDEX` 放进读路径换来的是「初次查询可能被并发写锁死成不透明报错」。
