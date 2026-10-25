"""文档-代码一致性门禁：docs/architecture.md 与 README.md 不得漂移。

背景（第 11 轮工作项 3）：架构文档三处漂移（A28）+ README 测试数口径漂移（A27）。
这些测试从代码原文提取事实，再核对文档是否如实描述——文档引用的代码行号也一并
校验，代码挪动时测试会先红，提醒同步改文档。
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARCHITECTURE = REPO / "docs" / "architecture.md"
README = REPO / "README.md"
SCHEMA = REPO / "src" / "secondbrain_mcp" / "index" / "schema.py"
SEARCHER = REPO / "src" / "secondbrain_mcp" / "index" / "searcher.py"

PHRASE_MULTIPLIER = "score *= 1.0 + PHRASE_BONUS * 2"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _chunks_columns_in_schema() -> list[str]:
    """按声明顺序提取 schema.py 里 CREATE TABLE chunks 的列名。"""
    sql = _read(SCHEMA)
    m = re.search(r"CREATE TABLE IF NOT EXISTS chunks\s*\((.*?)\);", sql, re.DOTALL)
    assert m, "schema.py 里找不到 CREATE TABLE IF NOT EXISTS chunks 块"
    return [line.split()[0] for line in m.group(1).splitlines() if line.strip()]


def test_chunks_sql_block_lists_title_matching_schema():
    """A28-1：chunks 摘要行必须与 schema.py 的 CREATE TABLE chunks 逐列对齐。

    schema.py:104 声明 ``title TEXT NOT NULL DEFAULT ''``，文档的 chunks 行
    此前漏掉了 title 列。
    """
    schema_lines = _read(SCHEMA).splitlines()
    assert "title TEXT NOT NULL DEFAULT" in schema_lines[103], (
        "schema.py:104 应声明 title 列；若代码挪动了，请同步更新本测试与文档"
    )

    doc = _read(ARCHITECTURE)
    m = re.search(r"^chunks\((.*)\)\s*$", doc, re.MULTILINE)
    assert m, "docs/architecture.md 的 SQL 块里找不到 chunks(...) 行"
    doc_columns = [c.strip().removesuffix(" PK") for c in m.group(1).split(",")]

    expected = _chunks_columns_in_schema()
    assert doc_columns == expected, (
        "docs/architecture.md 的 chunks 行与 schema.py 的 CREATE TABLE chunks 不一致:\n"
        f"  文档: {doc_columns}\n  代码: {expected}"
    )


def test_fusion_documents_phrase_bonus_multiplier():
    """A28-2：融合小节必须补上 PHRASE_BONUS 乘子及其生效条件。

    searcher.py:1158-1159 在 RRF 名次分之后执行
    ``if entry["phrase_level"] <= 1: score *= 1.0 + PHRASE_BONUS * 2``，
    文档的融合小节此前只写了纯 RRF。
    """
    searcher_lines = _read(SEARCHER).splitlines()
    assert 'entry["phrase_level"] <= 1' in searcher_lines[1157], (
        "searcher.py:1158 应是 phrase_level 守卫；代码挪动请同步更新文档引用"
    )
    assert PHRASE_MULTIPLIER in searcher_lines[1158], (
        "searcher.py:1159 应是 PHRASE_BONUS 乘子；代码挪动请同步更新文档引用"
    )

    doc = _read(ARCHITECTURE)
    start = doc.index("**融合**")
    fusion_para = doc[start : doc.index("\n\n", start)]
    assert PHRASE_MULTIPLIER in fusion_para, "融合小节缺少 PHRASE_BONUS 乘子公式"
    assert "phrase_level<=1" in fusion_para, "融合小节未注明乘子仅在 phrase_level<=1 时生效"
    assert "searcher.py:1158-1159" in fusion_para, "融合小节未引用 searcher.py:1158-1159"


def test_stub_penalty_out_of_semantic_gates_section():
    """A28-3：「正文不足 120 字符减半」不是语义门禁，必须移出两道门禁清单。

    searcher.py:1160-1162 在 RRF 融合出最终分之后，对整篇正文不足
    stub_body_chars（默认 120，searcher.py:272-273）的文档乘 stub_penalty
    （默认 0.5）——词法命中同样吃到。此前文档把它列在「语义通道有两道门禁」
    之下，标称两道却列了三条。
    """
    searcher_lines = _read(SEARCHER).splitlines()
    assert "note_body = note_bodies.get(note" in searcher_lines[1159]
    assert "self.stub_body_chars" in searcher_lines[1160]
    assert "self.stub_penalty" in searcher_lines[1161]
    assert "stub_body_chars: int = 120," in searcher_lines[271]
    assert "stub_penalty: float = 0.5," in searcher_lines[272]

    doc = _read(ARCHITECTURE)
    gates = doc.index("语义通道有两道门禁")
    lines = doc[gates:].splitlines()
    bullets: list[str] = []
    for line in lines[1:]:
        if line.startswith("- "):
            bullets.append(line)
        elif bullets:
            break  # 门禁清单结束
    assert len(bullets) == 2, f"语义门禁清单应为恰好两条，实际 {len(bullets)} 条: {bullets}"
    for bullet in bullets:
        assert "120" not in bullet and "减半" not in bullet, (
            f"语义门禁清单里不应再有正文长度惩罚: {bullet}"
        )

    # 改述段必须出现在门禁清单之后、下一节之前：作用于融合后最终分、
    # 词法命中同吃，并给出代码与默认值引用。
    restated = "\n".join(lines[1 + len(bullets) :]).split("## 错误契约")[0]
    assert "正文不足 120 字符" in restated, "未改述正文 120 字符惩罚本身"
    assert "最终分" in restated and "RRF" in restated, "未说明该惩罚作用于 RRF 融合后的最终分"
    assert "词法命中" in restated, "未说明词法命中同样吃到该惩罚"
    assert "1160-1162" in restated, "未引用 searcher.py:1160-1162"
    assert "stub_body_chars=120" in restated and "stub_penalty=0.5" in restated, (
        "未给出默认值 stub_body_chars=120 / stub_penalty=0.5"
    )
    assert "272-273" in restated, "未引用默认值所在 searcher.py:272-273"


def test_readme_avoids_hardcoded_test_count():
    """A27：README 状态行的「175+ 个测试」随用例增长漂移（实测 313 passed, 2 skipped）。

    改为不随用例数漂移的口径（单元+e2e 门禁全绿），全文不再出现字面 175。
    """
    readme = _read(README)
    assert "175" not in readme, "README.md 仍含字面 175（测试数已漂移: 实测 313 passed, 2 skipped）"
    status_line = readme.splitlines()[4]
    assert not re.search(r"\d+\+?\s*个测试", status_line), (
        f"README.md:5 仍写了会随用例数漂移的测试数字: {status_line}"
    )
    assert "单元" in status_line and "e2e" in status_line, "README.md:5 应改用 单元+e2e 门禁口径"
