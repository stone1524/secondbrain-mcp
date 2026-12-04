"""文档-代码一致性门禁（语义 / AST 锚点版）：docs/architecture.md 与 README.md 不得漂移。

从代码 AST 与 SQL DDL 提取真实不变量，再核对文档语义，不再绑定脆弱的绝对行号。
"""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path

from secondbrain_mcp.index.searcher import Searcher

REPO = Path(__file__).resolve().parents[2]
ARCHITECTURE = REPO / "docs" / "architecture.md"
README = REPO / "README.md"
README_ZH = REPO / "README.zh-CN.md"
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


def _method_source(source: str, class_name: str, method_name: str) -> str:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    segment = ast.get_source_segment(source, item)
                    assert segment is not None
                    return segment
    raise AssertionError(f"{class_name}.{method_name} not found")


def test_chunks_sql_block_lists_title_matching_schema():
    """chunks 摘要行必须与 schema.py 的 CREATE TABLE chunks 逐列对齐。"""
    expected = _chunks_columns_in_schema()
    assert "title" in expected, "schema.py CREATE TABLE chunks 必须声明 title 列"

    doc = _read(ARCHITECTURE)
    m = re.search(r"^chunks\((.*)\)\s*$", doc, re.MULTILINE)
    assert m, "docs/architecture.md 的 SQL 块里找不到 chunks(...) 行"
    doc_columns = [c.strip().removesuffix(" PK") for c in m.group(1).split(",")]
    assert doc_columns == expected, (
        "docs/architecture.md 的 chunks 行与 schema.py 的 CREATE TABLE chunks 不一致:\n"
        f"  文档: {doc_columns}\n  代码: {expected}"
    )


def test_fusion_documents_phrase_bonus_multiplier():
    """融合小节必须与 Searcher._fuse 的 PHRASE_BONUS 乘子及生效条件保持一致。"""
    fuse_src = _method_source(_read(SEARCHER), "Searcher", "_fuse")
    assert 'entry["phrase_level"] <= 1' in fuse_src
    assert PHRASE_MULTIPLIER in fuse_src

    doc = _read(ARCHITECTURE)
    start = doc.index("**融合**")
    fusion_para = doc[start : doc.index("\n\n", start)]
    assert PHRASE_MULTIPLIER in fusion_para, "融合小节缺少 PHRASE_BONUS 乘子公式"
    assert "phrase_level<=1" in fusion_para, "融合小节未注明乘子仅在 phrase_level<=1 时生效"


def test_stub_penalty_out_of_semantic_gates_section():
    """「正文不足 120 字符减半」不是语义门禁，须在融合段与 Searcher.__init__ 默认值保持一致。"""
    fuse_src = _method_source(_read(SEARCHER), "Searcher", "_fuse")
    assert "note_body = note_bodies.get(note" in fuse_src
    assert "self.stub_body_chars" in fuse_src
    assert "self.stub_penalty" in fuse_src

    sig = inspect.signature(Searcher.__init__)
    assert sig.parameters["stub_body_chars"].default == 120
    assert sig.parameters["stub_penalty"].default == 0.5

    doc = _read(ARCHITECTURE)
    gates = doc.index("语义通道有两道门禁")
    lines = doc[gates:].splitlines()
    bullets: list[str] = []
    for line in lines[1:]:
        if line.startswith("- "):
            bullets.append(line)
        elif bullets:
            break
    assert len(bullets) == 2, f"语义门禁清单应为恰好两条，实际 {len(bullets)} 条: {bullets}"
    for bullet in bullets:
        assert "120" not in bullet and "减半" not in bullet, (
            f"语义门禁清单里不应再有正文长度惩罚: {bullet}"
        )

    restated = "\n".join(lines[1 + len(bullets) :]).split("## 错误契约")[0]
    assert "正文不足 120 字符" in restated
    assert "最终分" in restated and "RRF" in restated
    assert "词法命中" in restated
    assert "stub_body_chars=120" in restated and "stub_penalty=0.5" in restated


def test_readme_avoids_hardcoded_test_count():
    """README.md 与 README.zh-CN.md 均不得硬编码会随用例数漂移的测试数字，且须互相链接。"""
    for path in (README, README_ZH):
        text = _read(path)
        assert "175" not in text, f"{path.name} 仍含历史漂移数字 175"
        head = "\n".join(text.splitlines()[:20])
        assert not re.search(r"\d+\+?\s*(?:个测试|tests\b)", head, re.IGNORECASE), (
            f"{path.name} 头部不应硬编码会漂移的测试数字"
        )
    assert "README.zh-CN.md" in _read(README)
    assert "README.md" in _read(README_ZH)
