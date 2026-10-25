# 架构总览

## 分层

依赖只向下。`core` 与其中的 `policy` 不 import 包内任何其他模块，因此任何层都可以依赖它，它不能反向依赖。

```
adapters/   mcp_stdio.py, cli.py        只做协议转换
    ↓
tools/      registry.py                 参数 schema、错误映射
    ↓
services/   notes, archive, review      用例编排
    ↓
index/      indexer, searcher, text, embed, schema
    ↓
core/       policy, locking, atomic, audit, errors, config
```

## 单一策略源

`core/policy.py` 是唯一做分区判定的地方。生产系统里同一条隐私规则被写了四遍——网关、RAG 索引器、清理收集器、维护脚本——其中三份用原始字符串做大小写敏感比较。在 Windows 上，当目录拼写与硬编码前缀不一致时，私有区会被静默关闭。这是本次重构的第一个动机。

## 分区表

| 分区 | 可读 | 可写 | 进索引 | 默认结果 |
|---|---|---|---|---|
| `PRIVATE`（95_Private, .obsidian） | 否 | 否 | 否 | 否 |
| `ARCHIVE`（98_Archive） | 是 | 是 | 否 | 否 |
| `AUXILIARY`（90_Agent） | 是 | 是 | 是 | 是 |
| `LEXICAL_ONLY`（30_Resources/FileIndex） | 是 | 是 | 只建词法 | 是 |
| `GENERATED`（audit、candidates、聚合索引） | 是 | 是 | 否 | 否 |
| `STANDARD` | 是 | 是 | 是 | 是 |

三条需要说明理由：

**`AUXILIARY` 在默认结果里。** 90_Agent 曾被默认排除（「进索引但需显式 `paths` 才返回」）；在真实 vault 上它占 19/44 篇文档，包括全库密度最高的技术笔记（RAG 检索试点报告）——一条本想挡住运维噪音的规则挡住了答案。v0.2 将其并入默认 scope，`core/policy.py` 的 `in_default_scope` 是唯一判定源；现在只有 `98_Archive` 仍需显式请求（历史内容而非现行知识）。旧文档中「默认结果：否，需传 paths」的表述自该变更起失效。

**`ARCHIVE` 不进索引。** 真实 vault 里有 860 篇归档笔记，绝大多数是机器生成的会话产物。让它们进索引，会在工作流类关键词上压过真实笔记——这正是生产系统排除它们的原因。

**`GENERATED` 完全不索引**，而不是「索引但排后面」。聚合知识索引把每一篇其他笔记的标题都重复了一遍，所以对几乎任何查询都有词法命中；做成可检索文档时，它在影子比对里大量占据 rank 1。它是索引，不是文档。检索 scope 与索引能力对齐：显式 `paths` 也不返回该区——此前显式前缀会得到一个「scope 放行、候选为零」的静默空结果；按名查找走 `note_read` / `note_list`。

## 索引结构

```sql
documents(path PK, content_hash, size, mtime, updated_at, embed_state, active)
chunks(id PK, path, heading, title, ordinal, content, token_count, body_chars, active)
postings(chunk_id, term, tf)                    -- 倒排索引
embeddings(chunk_id PK, fingerprint, dim, vector)
model_meta(fingerprint PK, model_name, dim, revision, prefix_scheme, created_at)
meta(key PK, value)
```

`documents.embed_state` 取 `EMBEDDED` / `LEXICAL_ONLY` / `FAILED`。它存在的理由：生产索引只看内容哈希判断「未变更」，一次嵌入失败提交了空向量之后就永远认为这篇不用再处理。实测库里 74/228 个 chunk 永久没有向量，包括整个 Inbox。

`embeddings.fingerprint` 覆盖模型名、维度、库版本、前缀方案。换模型会触发全量向量重建，而不是用同一个模型名把两个向量空间混在一起。

## 检索

**词法**：`postings` 上的 BM25，`k1=1.2`、`b=0.75`。长度归一化只用真实散文——文件桩每个只有几个 token，否则会把平均值压到接近零。词项表只有一个来源：`Chunk` 自带 tokenize 的结果（文件名词干也一并入集合），索引器直接把它写进 `postings`，不再二次分词。二次分词曾丢掉 H1 标题（标题不在任何 chunk 的 heading 里），让笔记按自己的名字搜不到；文件名为英文而 H1 为中文的笔记同样按英文名搜不到。中英混排词按文字系统切开再建 bigram（`关于Watering的内容` → `关于`/`内容`/`watering`），连字符词同时索引各段（`end-to-end` ↔ `end to end`），否则这些词形与查询侧永不相等。`df` 按**去重后的活动文档数**统计——按 postings 行数统计时，一篇多 chunk 笔记会把 df 放大到超过 N，Robertson-Sparck Jones 的 idf 转负，BM25 排序直接反转。

**语义**：每个 generation 把全部向量拼成 `(n_chunks, dim)` 矩阵，查询做一次矩阵乘。

**融合**：RRF，`score = Σ 1/(60 + rank)`，每路深度 50。RRF 之后对标题结构命中（整句查询或剥掉包装后的核心命中笔记名，`phrase_level<=1`）补乘子 `score *= 1.0 + PHRASE_BONUS * 2`（`PHRASE_BONUS = 0.5`；`searcher.py:1158-1159`）——标题命中必须在 RRF 里存活：没有它，包装查询（「关于X的内容」）会被「语义过门 + 弱词法」的两票压过标题持有者，哪怕后者 BM25 高达 2506（代码注释自证该乘子 load-bearing，`searcher.py:1154-1157`）。

生产用的公式是 `lexical + cosine * 2`。实测词法分 3–35、余弦 0–1，向量最多贡献 2 分，而词法经常已经 14 分。后果可量化：11 条两种引擎都命中的查询里，混合检索与纯关键词检索的排名**完全一致**。RRF 比较名次而不是量纲，任一路都无法靠数值尺度压过另一路。

语义通道有两道门禁：

- 只靠语义命中的条目必须越过相似度下限，下限按查询与笔记的语言对校准：同语言对 0.55，跨中英边界对 0.42——zh 调优的嵌入模型跨语言系会丢余弦，demo vault 实测跨语言真命中落在 0.43–0.53，单一 0.55 会全部挡掉；
- 必须越过最小 token 数（20），按**整篇笔记**计量——命中分块自身或全篇分块合计过线均可，分节清单笔记（每节十几个 token）不再整体失明，近空占位则两者皆不过。

在 22 篇的活跃语料上，近空的 persona 占位文件靠近语料质心，会仅凭余弦就在无关查询上排到前列，而词法分是 0。

此外还有一道收尾惩罚，不属于上面的语义门禁：RRF 融合得到最终分之后，正文不足 120 字符的文档得分乘 0.5——它作用于 RRF 融合后的最终分，词法命中同吃，近空占位无论从哪一路冒头都会被压下去（`searcher.py:1160-1162`；默认 `stub_body_chars=120`、`stub_penalty=0.5`，`searcher.py:272-273`）。

## 错误契约

所有可恢复失败都是 `GatewayError`，带稳定的 `code`、`message` 和 `recovery` 指令，以结构化 payload 返回。MCP SDK 会把普通异常压成 `"Error executing tool X"`，消息直接丢失——所以生产系统里那句精心写的「用当前哈希重试」从没到达过模型，乐观并发对调用方是不可见的。

## 并发与持久性

- **锁带归属令牌。** 原先，一个锁被当作 stale 抢走后，原持有者会在 `finally` 里把**新持有者的锁**改名移走，互斥直接失效。
- **`expected_hash` 必填。** 可选哈希意味着调用方只要不传参数就能完全绕过并发控制。
- **写入原子化**（`temp → fsync → os.replace`）。原先全部原地写，进程被杀就留下半截笔记。
- **审计记录 intent 与 outcome**，并带哈希链。原先只在变更前写一行、变更后不写，被拒绝的写和成功的写长得一模一样。
- **manifest 路径视为不可信输入。** 恢复时每条 `from`/`to` 都重新走路径策略；`pathlib` 的 `/` 运算符在右操作数是绝对路径时会丢弃左边，`..` 则能直接走出 vault。

## 设计原则

| 原则 | 含义 |
|---|---|
| 文件是真相 | Vault 永远是纯 Markdown；受控写只走网关 |
| 乐观并发 | 写前必读，`expected_hash` 不匹配即拒绝 |
| 无删除 | 物理删除永远是人的动作；网关只提供归档 + 回滚清单 |
| 索引可弃 | 索引是派生物，可随时全量重建 |
| 隐私默认拒绝 | 私有分区不进读取、不进索引、不进检索 |

## 与同类项目的差异

多数 Obsidian MCP 工具只做「读」。本项目的重心是**受控的写**：哈希锁、审计、无删除归档，让 agent 能长期协作而不毁库。另一个差异是检索质量用可失败的评测门禁验收，而不是靠体感——见 `docs/evaluation.md`。
