"""Targeted post-write re-indexing: per-path dirty markers + Indexer.rebuild_paths.

Pre-targeted behavior: every gateway mutation dropped one timestamp marker, so
the next search re-walked the whole vault (one os.stat per file) to find the
one changed note. The marker now names the paths, and the next search
re-indexes exactly those under the same index-rebuild lock.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

import secondbrain_mcp.index.indexer as indexer_module
from secondbrain_mcp.adapters.mcp_stdio import build_registry, dispatch
from secondbrain_mcp.core.config import Settings
from secondbrain_mcp.core.locking import FileLock


def make_settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    (vault / "00_Inbox/Web").mkdir(parents=True)
    (vault / "10_Notes").mkdir(parents=True)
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


def _marker_paths(settings: Settings) -> list[str]:
    directory = settings.rag_db.parent / "index-dirty-paths"
    if not directory.exists():
        return []
    return sorted(
        marker.read_text(encoding="utf-8").strip()
        for marker in directory.glob("*.marker")
    )


def _active_rows(settings: Settings) -> dict[str, int]:
    connection = sqlite3.connect(settings.rag_db)
    try:
        return dict(
            connection.execute("SELECT path, active FROM documents").fetchall()
        )
    finally:
        connection.close()


def test_append_then_search_reindexes_only_the_changed_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry, settings = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create",
        {"folder": "Web", "filename": "t.md", "content": "# T\n\noriginal body"},
        registry,
    )
    dispatch("index_rebuild", {}, registry)
    assert _marker_paths(settings) == []

    read = dispatch("note_read", {"note": created["created"]}, registry)
    appended = dispatch(
        "note_append",
        {
            "note": created["created"],
            "content": "appended unique zebra",
            "expected_hash": read["hash"],
        },
        registry,
    )
    assert appended.get("isError") is not True, appended
    assert _marker_paths(settings) == [created["created"]]

    walks = {"count": 0}
    original_walk = indexer_module._walk

    def counting_walk(root: Path) -> list[Path]:
        walks["count"] += 1
        return original_walk(root)

    monkeypatch.setattr(indexer_module, "_walk", counting_walk)
    found = dispatch("search", {"query": "zebra"}, registry)
    monkeypatch.undo()

    assert walks["count"] == 0, "the targeted re-index must not walk the vault"
    assert found["index_note"] == "changed notes were re-indexed incrementally", found
    assert [hit["note"] for hit in found["hits"]] == [created["created"]]
    assert _marker_paths(settings) == [], "the search must consume the marker"


def test_note_move_marks_both_endpoints_and_retires_the_old_row(
    tmp_path: Path,
) -> None:
    registry, settings = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create",
        {"folder": "Web", "filename": "m.md", "content": "# M\n\nmoving body"},
        registry,
    )
    dispatch("index_rebuild", {}, registry)
    read = dispatch("note_read", {"note": created["created"]}, registry)

    moved = dispatch(
        "note_move",
        {
            "note": created["created"],
            "destination": "10_Notes/moved.md",
            "expected_hash": read["hash"],
        },
        registry,
    )
    assert moved.get("isError") is not True, moved
    assert set(_marker_paths(settings)) == {
        created["created"],
        "10_Notes/moved.md",
    }

    found = dispatch("search", {"query": "moving body"}, registry)
    assert [hit["note"] for hit in found["hits"]] == ["10_Notes/moved.md"]
    assert _marker_paths(settings) == []

    rows = _active_rows(settings)
    assert rows[created["created"]] == 0, "the old spelling must be retired"
    assert rows["10_Notes/moved.md"] == 1


def test_case_only_rename_via_move_keeps_one_identity(tmp_path: Path) -> None:
    """The NTFS trap: after GARDEN.md -> garden.md the old spelling answers
    ``is_file()`` too, so the targeted pass must retire the old row via the
    resolve()-spelling comparison instead of trusting file existence.

    On a case-sensitive filesystem the two spellings are distinct files, so
    the rename is an ordinary move and only one identity may survive either
    way. Both branches are asserted from whichever platform is running, so
    the contract is pinned on both."""
    registry, settings = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create",
        {"folder": "Web", "filename": "GARDEN.md", "content": "# Garden\n\ngarden body"},
        registry,
    )
    dispatch("index_rebuild", {}, registry)
    read = dispatch("note_read", {"note": created["created"]}, registry)

    moved = dispatch(
        "note_move",
        {
            "note": created["created"],
            "destination": "00_Inbox/Web/garden.md",
            "expected_hash": read["hash"],
        },
        registry,
    )
    assert moved.get("isError") is not True, moved
    found = dispatch("search", {"query": "garden body"}, registry)
    notes = [hit["note"] for hit in found["hits"]]
    assert notes == ["00_Inbox/Web/garden.md"], notes
    assert notes.count("00_Inbox/Web/garden.md") == 1, "df must not double"

    rows = _active_rows(settings)
    assert rows["00_Inbox/Web/garden.md"] == 1
    if os.path.normcase("A") == os.path.normcase("a"):
        # Case-insensitive filesystem: one file, so the old spelling must be
        # retired rather than left as a second active identity.
        assert rows["00_Inbox/Web/GARDEN.md"] == 0
    else:
        # Case-sensitive: two files, so the source spelling is simply gone.
        assert "00_Inbox/Web/GARDEN.md" not in rows or rows["00_Inbox/Web/GARDEN.md"] == 0


def test_patch_preview_writes_no_marker(tmp_path: Path) -> None:
    registry, settings = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create",
        {"folder": "Web", "filename": "p.md", "content": "# P\n\npreview body"},
        registry,
    )
    dispatch("index_rebuild", {}, registry)
    read = dispatch("note_read", {"note": created["created"]}, registry)

    preview = dispatch(
        "note_patch",
        {
            "note": created["created"],
            "expected_hash": read["hash"],
            "operation": "replace",
            "target": "preview body",
            "content": "replaced body",
            "preview": True,
        },
        registry,
    )
    assert preview.get("isError") is not True, preview
    assert _marker_paths(settings) == [], "a preview writes nothing and marks nothing"

    applied = dispatch(
        "note_patch",
        {
            "note": created["created"],
            "expected_hash": read["hash"],
            "operation": "replace",
            "target": "preview body",
            "content": "replaced body",
            "preview": False,
        },
        registry,
    )
    assert applied.get("isError") is not True, applied
    assert _marker_paths(settings) == [created["created"]]


def test_blocked_targeted_reindex_still_answers_from_the_old_index(
    tmp_path: Path,
) -> None:
    registry, settings = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create",
        {"folder": "Web", "filename": "b.md", "content": "# B\n\nbefore zebra"},
        registry,
    )
    dispatch("index_rebuild", {}, registry)
    read = dispatch("note_read", {"note": created["created"]}, registry)
    dispatch(
        "note_append",
        {
            "note": created["created"],
            "content": "after zebra",
            "expected_hash": read["hash"],
        },
        registry,
    )

    lock = FileLock(
        settings.lock_dir, settings.rag_db, relative_name="index-rebuild"
    )
    lock.acquire()
    try:
        found = dispatch("search", {"query": "zebra"}, registry)
    finally:
        lock.release()

    assert found.get("isError") is not True, found
    assert found["index_note"] == (
        "index rebuild is running in another process; results may be partial"
    )
    # Honest partial answer: the pre-write index still matches the query.
    assert [hit["note"] for hit in found["hits"]] == [created["created"]]
    assert _marker_paths(settings), "the marker must survive a blocked re-index"
