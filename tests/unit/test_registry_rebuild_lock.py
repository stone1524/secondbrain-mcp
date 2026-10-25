"""A6: the index-rebuild lock window is explicit and separately configurable.

registry.py's two index-rebuild lock sites — the lazy ``_ensure_index`` repair
and the ``index_rebuild`` tool — constructed ``FileLock`` without
``stale_after_seconds``, so the per-note default (300s) applied. The embedded
rebuild measured 16.7s at 1500 notes and scales linearly (~111s at 10k); a 3x
slower machine crosses 300s while the first rebuild still holds the lock, and
the next contender rotates the LIVE lock away and rebuilds concurrently (SQLite
writer contention plus duplicated embedding cost). Both sites pass the window
explicitly now, fed by ``SB_INDEX_REBUILD_LOCK_STALE_SECONDS`` (default 3600) —
deliberately separate from the per-note ``SB_STALE_LOCK_SECONDS`` (300), because
a rebuild takes minutes at scale while a note edit does not.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import pytest

from secondbrain_mcp.adapters.mcp_stdio import build_registry, dispatch
from secondbrain_mcp.core.audit import AuditLog
from secondbrain_mcp.core.config import Settings, load_settings
from secondbrain_mcp.index.embed import build_embedder
from secondbrain_mcp.index.indexer import Indexer
from secondbrain_mcp.index.searcher import Searcher
from secondbrain_mcp.services.archive import ArchiveService
from secondbrain_mcp.services.notes import NoteService
from secondbrain_mcp.services.review import ReviewService
from secondbrain_mcp.tools import registry as registry_module
from secondbrain_mcp.tools.registry import build_tools


class RecordingLock:
    """FileLock stand-in: records construction kwargs, locks nothing.

    The ``stale_after_seconds`` default mirrors FileLock's own (300s), so a
    call site that fails to pass the kwarg shows up as the per-note default —
    exactly the defect under test.
    """

    captures: ClassVar[list[dict]] = []

    def __init__(
        self,
        lock_dir,
        target,
        *,
        stale_after_seconds: float = 300.0,
        relative_name: str | None = None,
    ):
        RecordingLock.captures.append(
            {
                "lock_dir": lock_dir,
                "target": target,
                "stale_after_seconds": stale_after_seconds,
                "relative_name": relative_name,
            }
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


@pytest.fixture()
def lock_captures(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Replace FileLock in the registry's namespace and return the captures."""
    RecordingLock.captures = []
    monkeypatch.setattr(registry_module, "FileLock", RecordingLock)
    return RecordingLock.captures


def parsed_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Settings resolved through load_settings, so the knob under test is the
    parsed environment value. The vault/state roots are pinned to tmp_path and
    the vault env vars cleared so the outer environment cannot leak in; each
    test sets the knob it exercises."""
    for name in ("SB_VAULT_ROOT", "OBSIDIAN_VAULT_ROOT", "SB_STATE_ROOT", "SB_RAG_DB"):
        monkeypatch.delenv(name, raising=False)
    vault = tmp_path / "vault"
    (vault / "00_Inbox/Web").mkdir(parents=True, exist_ok=True)
    (vault / "00_Inbox/Web/monthly-review.md").write_text(
        "---\nstatus: confirmed\ntags: [review]\n---\n\n# 每月检视\n\n每月复盘一次。\n",
        encoding="utf-8",
    )
    return load_settings(vault_root=vault, state_root=tmp_path / "state")


def make_tools(settings: Settings, **build_tools_kwargs) -> dict:
    """Mirror adapters/mcp_stdio.build_registry's construction with a lexical
    embedder (these tests exercise lock wiring, not ranking), forwarding any
    extra build_tools kwargs — notably index_rebuild_lock_stale_seconds."""
    settings.state_root.mkdir(parents=True, exist_ok=True)
    audit = AuditLog(settings.audit_log, agent_label=settings.agent_label)
    embedder = build_embedder(
        settings.embed_model,
        enabled=False,
        cache_dir=settings.model_cache,
        batch_size=settings.embed_batch,
    )
    notes = NoteService(
        root=settings.vault_root,
        inbox_folders=settings.inbox_folders,
        lock_dir=settings.lock_dir,
        audit=audit,
        stale_lock_seconds=settings.stale_lock_seconds,
    )
    archive = ArchiveService(
        root=settings.vault_root,
        audit=audit,
        archive_dirname=settings.archive_dirname,
        lock_dir=settings.lock_dir,
        stale_lock_seconds=settings.stale_lock_seconds,
    )
    review = ReviewService(root=settings.vault_root)
    indexer = Indexer(settings.vault_root, settings.rag_db, embedder=embedder)
    searcher = Searcher(
        settings.rag_db,
        embedder=embedder,
        rrf_k=settings.rrf_k,
        rrf_depth=settings.rrf_depth,
        semantic_floor=settings.semantic_floor,
        semantic_floor_cross=settings.semantic_floor_cross,
        semantic_min_tokens=settings.semantic_min_tokens,
        stub_body_chars=settings.stub_body_chars,
        stub_penalty=settings.stub_penalty,
    )
    return build_tools(
        notes=notes,
        archive=archive,
        review=review,
        indexer=indexer,
        searcher=searcher,
        embedder=embedder,
        lock_dir=settings.lock_dir,
        vault_root=settings.vault_root,
        **build_tools_kwargs,
    )


def trigger_both_sites(settings: Settings, tools: dict) -> None:
    """Fire both construction sites: the lazy repair via a dirty marker + a
    status read, and the rebuild tool via an explicit index_rebuild call."""
    registry_module._mark_index_dirty(settings.rag_db)
    dispatch("index_status", {}, tools)
    dispatch("index_rebuild", {}, tools)


def test_both_rebuild_lock_sites_default_to_3600_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lock_captures: list[dict]
) -> None:
    """With the knob unset both sites must pass the 3600s rebuild window, not
    inherit FileLock's per-note 300s default (the A6 defect)."""
    monkeypatch.delenv("SB_INDEX_REBUILD_LOCK_STALE_SECONDS", raising=False)
    monkeypatch.delenv("SB_STALE_LOCK_SECONDS", raising=False)
    settings = parsed_settings(tmp_path, monkeypatch)
    tools = make_tools(settings)  # build_tools' own parameter default (no Settings leg)

    trigger_both_sites(settings, tools)

    assert len(lock_captures) == 2, lock_captures
    assert [c["relative_name"] for c in lock_captures] == [
        "index-rebuild",
        "index-rebuild",
    ]
    assert lock_captures[0]["stale_after_seconds"] == 3600.0, lock_captures[0]
    assert lock_captures[1]["stale_after_seconds"] == 3600.0, lock_captures[1]


def test_sb_index_rebuild_lock_stale_seconds_1800_reaches_both_sites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lock_captures: list[dict]
) -> None:
    """The parsed SB_INDEX_REBUILD_LOCK_STALE_SECONDS value must reach both
    lock sites, while the per-note knob stays at its own default."""
    monkeypatch.delenv("SB_STALE_LOCK_SECONDS", raising=False)
    monkeypatch.setenv("SB_INDEX_REBUILD_LOCK_STALE_SECONDS", "1800")
    settings = parsed_settings(tmp_path, monkeypatch)
    assert settings.index_rebuild_lock_stale_seconds == 1800.0
    assert settings.stale_lock_seconds == 300.0, (
        "the per-note knob must stay at its own default"
    )

    tools = make_tools(
        settings,
        index_rebuild_lock_stale_seconds=settings.index_rebuild_lock_stale_seconds,
    )
    trigger_both_sites(settings, tools)

    assert len(lock_captures) == 2, lock_captures
    assert [c["stale_after_seconds"] for c in lock_captures] == [1800.0, 1800.0]


def test_per_note_stale_seconds_do_not_leak_into_the_rebuild_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lock_captures: list[dict]
) -> None:
    """The two knobs are independent: SB_STALE_LOCK_SECONDS=111 moves the
    per-note services' window only; the rebuild lock still sees the
    SB_INDEX_REBUILD_LOCK_STALE_SECONDS value, not the per-note one."""
    monkeypatch.setenv("SB_STALE_LOCK_SECONDS", "111")
    monkeypatch.setenv("SB_INDEX_REBUILD_LOCK_STALE_SECONDS", "1800")
    settings = parsed_settings(tmp_path, monkeypatch)
    assert settings.stale_lock_seconds == 111.0
    assert settings.index_rebuild_lock_stale_seconds == 1800.0

    tools = make_tools(
        settings,
        index_rebuild_lock_stale_seconds=settings.index_rebuild_lock_stale_seconds,
    )
    trigger_both_sites(settings, tools)

    assert [c["stale_after_seconds"] for c in lock_captures] == [1800.0, 1800.0], (
        lock_captures
    )


def test_build_registry_forwards_the_env_knob_to_both_lock_sites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lock_captures: list[dict]
) -> None:
    """End-to-end through the real production assembly point: the env knob is
    parsed into Settings and build_registry must forward it into build_tools.

    The make_tools-based tests mirror the construction by hand, so they pass
    even if the bundled stdio server drops the kwarg — exactly the wiring gap
    the round-9 review found in adapters/mcp_stdio.py."""
    monkeypatch.delenv("SB_STALE_LOCK_SECONDS", raising=False)
    monkeypatch.setenv("SB_RAG_SEMANTIC", "false")  # lexical embedder: no model load
    monkeypatch.setenv("SB_INDEX_REBUILD_LOCK_STALE_SECONDS", "1800")
    settings = parsed_settings(tmp_path, monkeypatch)
    assert settings.index_rebuild_lock_stale_seconds == 1800.0

    tools, _ = build_registry(settings)
    trigger_both_sites(settings, tools)

    assert len(lock_captures) == 2, lock_captures
    assert [c["stale_after_seconds"] for c in lock_captures] == [1800.0, 1800.0]
