"""Semantic-gate calibration: the floor is per language pair and the token
gate measures substance at note granularity.

Both gates exist to keep near-empty placeholders (whose vectors hug the corpus
centroid) from out-ranking real notes on cosine alone — that property must
survive every recalibration, so each test that loosens a gate also pins the
placeholder case it must still catch.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from secondbrain_mcp.eval.run import notes_below_semantic_min_tokens
from secondbrain_mcp.index.embed import ModelInfo
from secondbrain_mcp.index.indexer import index_vault
from secondbrain_mcp.index.searcher import Query, Searcher
from secondbrain_mcp.index.text import cjk_ratio

# ---------------------------------------------------------------- helpers ----


class ScriptAxisEmbedder:
    """Deterministic vectors on a CJK/Latin axis pair with a fixed cross
    cosine: same-script texts are collinear (cos 1.0), opposite-script texts
    sit at CROSS_COS. Script-aware on purpose — the gates branch on script
    pair, and the real model cannot be a test dependency."""

    CROSS_COS = 0.5

    def __init__(self, dim: int = 8):
        generator = np.random.default_rng(7)
        cjk = generator.random(dim)
        cjk /= np.linalg.norm(cjk)
        other = generator.random(dim)
        other -= cjk * (cjk @ other)
        other /= np.linalg.norm(other)
        self._cjk = cjk
        self._latin = (
            self.CROSS_COS * cjk + math.sqrt(1.0 - self.CROSS_COS**2) * other
        )
        self._info = ModelInfo(name="axis-fake", dim=dim, revision="test", prefix_scheme="plain")

    @property
    def info(self) -> ModelInfo:
        return self._info

    def _vector(self, text: str):
        base = self._cjk if cjk_ratio(text) >= 0.5 else self._latin
        return base.astype(np.float32)

    def encode_passages(self, texts):
        return np.vstack([self._vector(text) for text in texts])

    def encode_query(self, text: str):
        return self._vector(text)


def make_vault(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    notes = {
        # The target: three sections, every chunk under semantic_min_tokens=20
        # distinct tokens, the note as a whole well over it (28) — the shape
        # that was structurally blind to the vector channel.
        "10_Notes/器材表.md": (
            "# 器材表\n\n## 双筒\n- 八乘四十二 两台 备用\n\n"
            "## 单筒\n- 观察镜 一台 可借\n\n## 记录\n- 借还登记 本\n"
        ),
        # Same-language filler: an English note the English query also cannot
        # match lexically, so the target's only path into the ranking is the
        # vector channel.
        "10_Notes/field-journal.md": (
            "# Field journal\n\nUnrelated prose about weather, tides and the "
            "walk out to the point. Nothing here shares a term with the query; "
            "the passage exists to hold the same-script cosine slot.\n"
        ),
        # The placeholder the gates exist for: frontmatter only, near-empty
        # everywhere, so *no* granularity of token count can clear the bar.
        "40_Persona/Model/current-profile.md": (
            "---\ntype: snapshot\nstate: placeholder\n---\n"
        ),
    }
    for rel, content in notes.items():
        target = vault / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return vault


# ------------------------------------------------------------ cjk_ratio -----


def test_cjk_ratio_pure_mixed_and_scriptless() -> None:
    assert cjk_ratio("观鸟记录整理") == 1.0
    assert cjk_ratio("how often") == 0.0
    # 判定阈值本身要可复核：2 个汉字对 4 个字母是 1/3，4 对 4 恰好 0.5。
    assert cjk_ratio("观鸟abcd") == pytest.approx(1 / 3)
    assert cjk_ratio("观鸟abcd观鸟") == 0.5
    # 数字与符号不携带文字信号：只剩数字时返回 0.0 而非除零
    assert cjk_ratio("2026 03 01 - 42%") == 0.0
    assert cjk_ratio("") == 0.0


# ------------------------------------------------- language-pair floor ------


def _gate_entry(
    note: str, content: str, similarity: float, tokens: int, *, title: str = ""
) -> dict:
    return {
        "note": note,
        "heading": None,
        "title": title,
        "content": content,
        "token_count": tokens,
        "body_chars": tokens * 2,
        "semantic": similarity,
        "semantic_rank": 0,
    }


def test_cross_language_pair_faces_the_lower_floor() -> None:
    """The measured defect: a zh→en true rank-1 at cos 0.532, dropped by a
    floor calibrated on same-language pairs. A candidate whose script side
    differs from the query's must face semantic_floor_cross; a same-language
    candidate at the same cosine must stay behind the full floor."""
    searcher = Searcher("unused.db", semantic_floor=0.55, semantic_floor_cross=0.42)
    entries = [
        _gate_entry("n/en.md", "English prose about watering", 0.50, 30, title="Watering"),
        _gate_entry("n/zh.md", "中文正文关于浇花", 0.50, 30, title="浇花记录"),
        _gate_entry("n/zh-strong.md", "中文正文关于浇花", 0.56, 30, title="浇花记录"),
    ]
    kept, gates = searcher._apply_semantic_gates(
        entries, query_is_cjk=True, note_tokens={}
    )
    kept_notes = [entry["note"] for entry in kept]
    # 0.50 < 0.55 but >= 0.42 and the pair is zh-query/latin-note → admitted.
    assert "n/en.md" in kept_notes
    # Same cosine, same-language pair → the full floor still drops it.
    assert "n/zh.md" not in kept_notes
    assert "n/zh-strong.md" in kept_notes
    # Diagnostics name each floor value separately.
    assert any("semantic_floor>0.55" in gate for gate in gates)
    assert not any("semantic_floor>0.42" in gate for gate in gates), gates


def test_note_language_comes_from_the_title_not_the_matched_section() -> None:
    """鸟种清单's shape: a Chinese note whose best-matching section is Latin
    scientific names (cjk_ratio 0.16). A chunk-level verdict floors the
    English query against it as a same-language pair; the title must decide,
    or bilingual list notes stay unreachable in both directions."""
    searcher = Searcher("unused.db", semantic_floor=0.55, semantic_floor_cross=0.42)
    entries = [
        _gate_entry(
            "n/鸟种清单.md",
            "- 白鹭 Egretta garzetta - 普通翠鸟 Alcedo atthis - 鸳鸯 Aix galericulata",
            0.44,
            25,
            title="鸟种清单",
        ),
        # No H1 and no heading: the chunk's own text is the only evidence.
        _gate_entry("n/no-title.md", "plain latin body", 0.44, 30),
    ]
    kept, _ = searcher._apply_semantic_gates(
        entries, query_is_cjk=False, note_tokens={}
    )
    # Chinese title → cross pair for a Latin query → cross floor → admitted.
    assert [entry["note"] for entry in kept] == ["n/鸟种清单.md"]


def test_floor_pair_is_decided_per_candidate() -> None:
    """One query's candidate list holds both sides of the boundary, and each
    is floored by its own pair."""
    searcher = Searcher("unused.db", semantic_floor=0.55, semantic_floor_cross=0.42)
    entries = [
        _gate_entry("n/en.md", "English prose", 0.50, 30, title="Journal"),
        _gate_entry("n/zh.md", "中文正文", 0.50, 30, title="正文笔记"),
    ]
    kept, _ = searcher._apply_semantic_gates(
        entries, query_is_cjk=False, note_tokens={}
    )
    # Latin query: the latin note is same-pair (dropped at 0.50 < 0.55), the
    # CJK note is cross-pair (admitted at 0.50 >= 0.42).
    assert [entry["note"] for entry in kept] == ["n/zh.md"]


# ------------------------------------------------ note-level token gate -----


def test_min_token_gate_measures_substance_at_note_granularity() -> None:
    """设备清单's shape: every chunk under the bar, the note far over it. The
    note-level total must admit it; a placeholder-sized note total must not
    reopen the hole the gate exists for."""
    searcher = Searcher("unused.db", semantic_min_tokens=20)
    entries = [
        # chunk 16 tokens but the note's chunks sum to 50 → admitted.
        _gate_entry("n/sections.md", "第一节 短内容", 0.80, 16),
        # chunk 16 tokens and the whole note is 16 → placeholder-sized, dropped.
        _gate_entry("n/stub.md", "几乎为空", 0.80, 16),
        # a single chunk over the bar needs no note-level rescue.
        _gate_entry("n/tall.md", "一次就写够二十个词以上的正文内容", 0.80, 25),
    ]
    kept, gates = searcher._apply_semantic_gates(
        entries,
        query_is_cjk=True,
        note_tokens={"n/sections.md": 50, "n/stub.md": 16, "n/tall.md": 25},
    )
    assert [entry["note"] for entry in kept] == ["n/sections.md", "n/tall.md"]
    assert any("min_tokens>=20" in gate for gate in gates)


# --------------------------------------------------------- end to end ------


def test_section_split_note_reachable_only_through_the_vector_channel(
    tmp_path: Path,
) -> None:
    """End to end: an English query with zero lexical overlap against a
    section-split Chinese note. Under the old gates the note was unreachable
    (floor 0.55 > cross cosine 0.50, and no chunk could clear 20 tokens);
    under the calibrated gates it must surface through the vector channel —
    while the frontmatter-only placeholder, at the same cosine, stays out."""
    vault = make_vault(tmp_path)
    db = tmp_path / "index.db"
    embedder = ScriptAxisEmbedder()
    index_vault(vault, db, embedder=embedder)

    # Precondition pinned from the built index: the target's every chunk is
    # under the per-chunk bar while the note total clears it.
    import sqlite3

    connection = sqlite3.connect(db)
    try:
        rows = connection.execute(
            "SELECT token_count FROM chunks WHERE path = '10_Notes/器材表.md' AND active = 1"
        ).fetchall()
    finally:
        connection.close()
    chunk_tokens = [row[0] for row in rows]
    assert chunk_tokens and all(count < 20 for count in chunk_tokens), chunk_tokens
    assert sum(chunk_tokens) >= 20

    searcher = Searcher(db, embedder=embedder)
    hits, diagnostics = searcher.search(
        Query(text="how many binoculars can we borrow", limit=5)
    )
    notes = [hit.note for hit in hits]
    assert "10_Notes/器材表.md" in notes, notes
    assert all("current-profile" not in note for note in notes)
    assert diagnostics.semantic_enabled is True

    # The blindness report must agree with the gate: the section-split note
    # is no longer blind; the placeholder still is.
    blind = notes_below_semantic_min_tokens(db, searcher.semantic_min_tokens)
    assert "10_Notes/器材表.md" not in blind
    assert "40_Persona/Model/current-profile.md" in blind


def test_same_language_weak_cosine_is_still_gated() -> None:
    """The lower floor is a cross-language calibration, not a global loosening:
    a Latin query against Latin notes keeps the full floor. This mirrors
    test_cross_language_pair_faces_the_lower_floor from the other side of the
    boundary so neither direction's same-pair strictness rests on inference."""
    searcher = Searcher("unused.db", semantic_floor=0.55, semantic_floor_cross=0.42)
    entries = [
        _gate_entry("n/en.md", "English prose", 0.50, 30),
        _gate_entry("n/en.md", "English prose", 0.60, 30),
    ]
    kept, gates = searcher._apply_semantic_gates(
        entries, query_is_cjk=False, note_tokens={}
    )
    assert [entry["semantic"] for entry in kept] == [0.60]
    assert any("semantic_floor>0.55" in gate for gate in gates)


# ------------------------------------------- wrapper-core phrase rescue -----


def test_short_cjk_core_earns_the_phrase_rescue(tmp_path: Path) -> None:
    """观察点's shape: a wrapper query whose stripped core is a complete
    three-character Chinese title. The fixed ≥4 length bar (right for Latin
    stopword fragments) excluded it, and the title holder then lost rank-1 to
    a longer note that merely mentions the title — the exact cross-referencer
    defect the phrase rescue exists to prevent. Two hanzi must be enough;
    two Latin letters still must not be."""
    from secondbrain_mcp.index.searcher import query_cores

    vault = tmp_path / "vault" / "10_Notes"
    vault.mkdir(parents=True)
    # The title holder: short (stub-penalized), titled exactly like the core.
    (vault / "观察点.md").write_text(
        "# 观察点\n\n涨潮前后在湿地北岸蹲守比较合适。\n", encoding="utf-8"
    )
    # The mentioner: longer, lexically stronger, quotes the other note's
    # title in its body but is not titled it.
    (vault / "会刊索引.md").write_text(
        "# 会刊索引\n\n本期会刊收录了观鸟记录整理、观察点、设备清单三篇内容，"
        "并附上了湿地北岸蹲守的季节说明与更多背景材料。\n",
        encoding="utf-8",
    )
    db = tmp_path / "index.db"
    index_vault(vault.parent, db)
    searcher = Searcher(db)

    query = "what does my note say about 观察点"
    cores = query_cores(query)
    assert "观察点" in cores, "the wrapper must strip to the 3-char CJK core"

    hits, _ = searcher.search(Query(text=query, limit=5))
    assert hits, "the query must produce results"
    assert hits[0].note.endswith("观察点.md"), [hit.note for hit in hits[:3]]
