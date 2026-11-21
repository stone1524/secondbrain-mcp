# 路线图

## v0.1 — 2026-09（已发布）

**证明的事**：能从一个真实运行的个人系统里，把安全机制抽成带测试、带 CI 的开源工程。

- 安全三件套：哈希锁写 / 无删除归档回滚 / 隐私分区
- 关键词检索全量可用
- demo vault（合成内容）+ 快速开始文档
- pytest + ruff + GitHub Actions 全绿

## v0.2 — 2026-10（当前）

**证明的事**：检索质量可以量化验收，而且原系统的度量本身是错的——这件事能被发现、被修复、被复核。

- 单一策略源：四份互相矛盾的隐私规则合并为一处，修复大小写绕过
- 混合检索重写：RRF 取代量纲失配的 `lexical + cosine*2`
- 两道防噪门禁：语义下限 + 最小 token 数；近空桩降权
- 索引可自愈：`embed_state` 显式跟踪，失败次轮重试；模型指纹强制重建
- 正文编辑：`note_patch` 两阶段 diff 确认
- 评测重建：六类查询、四道可失败门禁（后续补丁新增第五道 `index_side_leak`，见下）
- 影子比对：新实现正确率高于被替换的旧实现，重叠度单独报告
- v0.2 补丁（schema v2–v4）：postings 丢标题、df 按行计数排序反转、中英混排/连字符词不可命中、英文文件名搜不到中文笔记、交叉引用长文压过正主（rank-1 结构性身份修复）——真实库 36 案 recall@5 0.861→1.000、recall@1 0.611→0.972，零回退；旧库自动重建
- v0.2 补丁（运维）：search 惰性重建（读不再静默清空旧库）、legacy manifest 可回滚（10/10 恢复可用）、Node 网关退役归档 + 夜间 harness 改测真实核心（healthcheck/CLI eval，暂存 state root 永不写 live 库）、依赖告警清零
- v0.2 补丁（评测效度）：零重叠探针集 `no_shared_term` 落地（15 例，构建期机械校验与目标标题/stem/标题头零共享词）；semantic win 判定改为「词法 rank-1 miss」，修正小语料上门禁结构性为 0；recall 门按标题派生用例口径化（探针由 semantic 门与 by_category 读数承担，headline recall 仍计全量）；by_category 全类目输出（空类目记 0）+ 语义不可达笔记（`semantic_blind_notes`）标记；eval 拒跑空索引与过期 schema；`cases-dev.json` 由 CI 再生成比对，防止用例文件滞后 policy 变更

## v0.3 — AI 提效与图谱检索（当前已落地核心项）

- [x] **一步检索取证（`search(include_content=True)`）**：单次调用直接返回命中全文、frontmatter、tags、outlinks 及可直接写入的 `content_hash`，消除 `search → note_read` 二次往返
- [x] **结构化检索与反向链接过滤**：`search` 支持按 `tags`（frontmatter + 正文 `#tag`）、`status`、`note_type`、`updated_after` / `updated_before` 日期范围及 `links_to`（`[[wikilinks]]` 反链）过滤，支持 `query=""` 纯结构化查询（基于 SQLite `document_meta` 表，0 磁盘扫描）
- [x] **`note_read` 按节切片、批量读取与双链图谱**：`section` 按标题切片（保留全文 `hash`）、`notes=[...]` 批量多篇读取、`include_links=True` 返回 `frontmatter`/`tags`/`outlinks`/`backlinks`
- [x] **`note_patch` 批量原子补丁（`operations=[...]`）** 与 **`note_list` 标签聚合（`tag` / `include_tags=True`）**
- [x] **热路径 I/O 与连接优化**：`Indexer._scan` 基于 `(size, mtime)` 快路径跳过未变更文件读盘哈希；`initialize()` 免 DDL 快路径；单次 `search` SQLite 连接合并至 ≤2 次
- [x] **`document_meta` 全链路快路径（P0 闭环）**：`note_list` 标签聚合、`search(include_content)` 元数据复用、六类结构化/反链过滤全部查 SQLite；`Searcher._meta_rows` 同代缓存使重复过滤 0 SQL 扫描；`include_content` 增加 50k 字符护栏与 `content_truncated` 标记；旧库缺行由 `backfill_document_meta` 仅补元数据
- [x] **路径级增量脏标记（P1）**：单文件写只标记受影响路径，写后首次 `search` 走 `Indexer.rebuild_paths` 只重建变更文件（含 NTFS 大小写重命名的旧拼写退役与 move 三重缺陷修复），免除全库 `os.walk`
- [x] **`note_read(outline_only=True)` 章节大纲探针**：~50 Token 拿标题树+每节字数+全文 hash，再精准 `section` 切片或直接 patch
- [x] **摘录命中词居中窗口**：长 chunk 的 `excerpt` 以首个命中词开窗，检索结果自带可读证据
- [ ] 多 vault 支持 / 权限分层
- [ ] 打包与发布：PyPI + `uvx` 一键运行
- [ ] 评测 holdout：`cases-test.json` 与 dev 分离（当前 8 篇可探笔记全在 dev，拆分会使类目失测，需先扩充 demo vault）
- 跨语言检索质量：~~`semantic_floor` 按语言对校准~~ 已完成（2026-10，v0.2.1：同语言对 0.55 / 跨语言对 0.42，文档语言按标题判定；demo vault 零重叠探针 8/15→12/15 进 top-5，`semantic_rank1_wins` 门转绿=3）。剩余 3 个 en→zh 探针经三组实验（方向分叉 floor 0.36、跨语言票权、标题拼入嵌入面）实测为模型层缺陷——正确笔记 cos 0.37–0.40 且模型自身排序里有 3–4 篇同库错误笔记在前，任何校准都放进更多噪声。唯一切实路径是换多语嵌入模型（资源取舍，需用户决策）
- CI 增加带模型缓存的 `--semantic` job：当前 CI 只跑词法，semantic 门、embedding 后端与真实 null-vector 覆盖在 CI 口径中为 uncovered（绿 CI 不代表向量通道健康）

## 设计边界

以下不在路线图内，写在这里是为了避免反复讨论：

- **不引入向量数据库或 ANN 索引。** 目标规模是数千篇笔记，暴力矩阵乘在毫秒级；引入外部服务换不来可感知的收益。
- **不做本地进程鉴权或签名。** 威胁模型是 agent 误操作与内容注入，不是本地恶意进程——见 `docs/threat-model.md`。
- **不提供删除能力。** 归档 + 回滚清单是上限，物理删除永远是人的动作。
