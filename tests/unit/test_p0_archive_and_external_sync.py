"""P0 regression tests: archive partition isolation, BM25 corpus-stats hygiene,
and external disk-write watermark detection."""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path

import numpy as np

from secondbrain_mcp.adapters.mcp_stdio import build_registry, dispatch
from secondbrain_mcp.core.config import Settings
from secondbrain_mcp.core.policy import IndexDecision, Zone, index_decision, zone_of
from secondbrain_mcp.index.embed import ModelInfo
from secondbrain_mcp.index.indexer import Indexer
from secondbrain_mcp.index.searcher import Query, Searcher


class _FakeEmbedder:
    @property
    def info(self) -> ModelInfo:
        return ModelInfo(name="fake-model", dim=4, revision="test", prefix_scheme="plain")

    def encode_passages(self, texts):
        out = np.zeros((len(texts), 4), dtype=np.float32)
        for idx, text in enumerate(texts):
            out[idx] = np.array([1.0, float(len(text) % 7 + 1), 0.5, 0.25], dtype=np.float32)
            out[idx] /= np.linalg.norm(out[idx])
        return out

    def encode_query(self, text: str):
        vec = np.array([1.0, 2.0, 0.5, 0.25], dtype=np.float32)
        return vec / np.linalg.norm(vec)


def _settings(tmp_path: Path, vault: Path) -> Settings:
    state = tmp_path / "state"
    return Settings(
        vault_root=vault.resolve(),
        state_root=state,
        agent_label="test",
        rag_db=state / "index.db",
        audit_log=state / "logs" / "audit.jsonl",
        lock_dir=state / "locks",
        semantic_enabled=False,
    )


def test_archive_auto_is_generated_and_never_indexed_while_review_embeds(tmp_path: Path) -> None:
    assert zone_of("98_Archive/Auto/orphan_index/stub.md") is Zone.GENERATED
    assert zone_of("98_archive/AUTO/x.md") is Zone.GENERATED
    assert index_decision("98_Archive/Auto/stub.md") is IndexDecision.SKIP
    assert zone_of("98_Archive/Review/manual/decision.md") is Zone.ARCHIVE
    assert zone_of("98_Archive/Superseded/old.md") is Zone.ARCHIVE

    vault = tmp_path / "vault"
    (vault / "10_Projects").mkdir(parents=True)
    (vault / "98_Archive/Auto/orphan_index").mkdir(parents=True)
    (vault / "98_Archive/Review/manual").mkdir(parents=True)
    (vault / "10_Projects/live.md").write_text(
        "# 现行架构方案\n\n" + "这是现行架构决策正文内容。" * 20 + "\n", encoding="utf-8"
    )
    (vault / "98_Archive/Auto/orphan_index/junk.md").write_text(
        "# junk\n\nIndexed metadata only. The source content was not copied.\n",
        encoding="utf-8",
    )
    (vault / "98_Archive/Review/manual/old-decision.md").write_text(
        "# 历史架构方案\n\n" + "这是被归档但仍有价值的历史决策正文。" * 20 + "\n",
        encoding="utf-8",
    )

    db = tmp_path / "state" / "index.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    Indexer(vault, db, embedder=_FakeEmbedder()).rebuild(include_archive=True)

    con = sqlite3.connect(db)
    rows = dict(con.execute("SELECT path, embed_state FROM documents WHERE active = 1").fetchall())
    con.close()

    assert "98_Archive/Auto/orphan_index/junk.md" not in rows
    assert rows["10_Projects/live.md"] == "EMBEDDED"
    assert rows["98_Archive/Review/manual/old-decision.md"] == "EMBEDDED"


def test_bm25_corpus_stats_immune_to_fileindex_and_archive_pollution(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / "10_Projects").mkdir(parents=True)
    (vault / "30_Resources/FileIndex").mkdir(parents=True)
    (vault / "98_Archive/Auto/orphan_index").mkdir(parents=True)
    (vault / "98_Archive/Review").mkdir(parents=True)

    prose = "详细架构规范与验证门禁说明。" * 40  # ~560 chars
    (vault / "10_Projects/guide.md").write_text(f"# 架构规范\n\n{prose}\n", encoding="utf-8")
    (vault / "10_Projects/other.md").write_text(f"# 运维手册\n\n{prose}\n", encoding="utf-8")

    for i in range(20):
        (vault / f"30_Resources/FileIndex/file-{i}.md").write_text(
            f"# file-{i}\n\nIndexed metadata only.\n", encoding="utf-8"
        )

    db_clean = tmp_path / "clean.db"
    Indexer(vault, db_clean).rebuild(include_archive=False)
    s_clean = Searcher(db_clean)
    hits_clean, _ = s_clean.search(Query(text="架构规范", mode="lexical"))

    # Add 50 auto-archived stubs and 10 reviewed archive notes that mention the same terms
    for i in range(50):
        (vault / f"98_Archive/Auto/orphan_index/stub-{i}.md").write_text(
            f"# stub-{i}\n\nIndexed metadata only.\n", encoding="utf-8"
        )
    for i in range(10):
        (vault / f"98_Archive/Review/hist-{i}.md").write_text(
            f"# 历史记录-{i}\n\n架构规范在历史阶段出现过。\n", encoding="utf-8"
        )

    db_noisy = tmp_path / "noisy.db"
    Indexer(vault, db_noisy).rebuild(include_archive=True)
    s_noisy = Searcher(db_noisy)
    hits_noisy, _ = s_noisy.search(Query(text="架构规范", mode="lexical"))

    # Default scope BM25 score and average_body must stay unpolluted by FileIndex stubs or archive
    assert s_clean._stats_cache["average_body"] > 400.0
    assert s_noisy._stats_cache["average_body"] == s_clean._stats_cache["average_body"]
    assert s_noisy._stats_cache["document_count"] == 22  # 2 prose + 20 FileIndex (no archive)
    assert hits_clean[0].note == "10_Projects/guide.md"
    assert hits_noisy[0].note == "10_Projects/guide.md"
    assert abs(hits_noisy[0].lexical_score - hits_clean[0].lexical_score) < 1e-6


def test_external_disk_write_detected_via_dir_watermark(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / "10_Projects").mkdir(parents=True)
    (vault / "10_Projects/initial.md").write_text("# 初始笔记\n\nalpha content\n", encoding="utf-8")

    registry, _ = build_registry(_settings(tmp_path, vault))
    first = dispatch("search", {"query": "alpha"}, registry)
    assert [h["note"] for h in first["hits"]] == ["10_Projects/initial.md"]

    # Simulate an external script/editor creating a new file without dirty markers.
    # Bump directory mtime explicitly so coarse filesystem timers always advance.
    new_file = vault / "10_Projects/external-added.md"
    new_file.write_text("# 外部新增\n\nexternal_watermark_token\n", encoding="utf-8")
    now = time.time() + 5.0
    os.utime(vault / "10_Projects", (now, now))

    second = dispatch("search", {"query": "external_watermark_token"}, registry)
    assert [h["note"] for h in second["hits"]] == ["10_Projects/external-added.md"]


def test_archive_only_auto_does_not_loop_rebuilds(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / "10_Projects").mkdir(parents=True)
    (vault / "98_Archive/Auto").mkdir(parents=True)
    (vault / "10_Projects/a.md").write_text("# A\n\nhello world\n", encoding="utf-8")
    (vault / "98_Archive/Auto/stub.md").write_text("# stub\n\njunk\n", encoding="utf-8")

    registry, _ = build_registry(_settings(tmp_path, vault))
    dispatch("index_rebuild", {}, registry)

    first = dispatch("search", {"query": "hello", "include_archive": True}, registry)
    assert "index_note" in first  # indexed archive on demand once

    second = dispatch("search", {"query": "hello", "include_archive": True}, registry)
    assert "index_note" not in second, f"should not loop rebuilds: {second}"
