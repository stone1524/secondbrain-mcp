"""The memoized root resolve must not weaken containment.

``NotePath.from_disk`` used to re-resolve the vault root for every discovered
file — 70% of ``note_list``'s wall time on a 4.8k-note Windows vault, all of it
re-canonicalizing one unchanged root. The fix memoizes only the *root*; the
per-file ``resolve()`` that catches symlink/junction escapes stays on the same
code path. These tests pin both halves: the cache actually engages, and a file
that escapes the root is still refused once the cache is warm.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from secondbrain_mcp.adapters.mcp_stdio import build_registry, dispatch
from secondbrain_mcp.core import policy
from secondbrain_mcp.core.config import Settings
from secondbrain_mcp.core.policy import NotePath, VaultPathError


@pytest.fixture(autouse=True)
def _clear_root_cache():
    """Each test starts from a cold cache; a warm entry from another test would
    hide the very thing being asserted."""
    policy._resolved_root.cache_clear()
    yield
    policy._resolved_root.cache_clear()


def test_from_disk_resolves_the_root_once_for_many_files(tmp_path: Path) -> None:
    """The whole point: N files, one root resolution."""
    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    files = []
    for index in range(20):
        path = vault / "10_Notes" / f"note-{index}.md"
        path.write_text(f"# n{index}\n", encoding="utf-8")
        files.append(path)

    for file in files:
        NotePath.from_disk(vault, file)

    info = policy._resolved_root.cache_info()
    assert info.misses == 1, info
    assert info.hits == len(files) - 1, info


def test_from_disk_still_rejects_a_file_outside_the_root_after_cache_is_warm(
    tmp_path: Path,
) -> None:
    """A warm root cache must not become an escape hatch: containment is
    decided per file, by resolving that file."""
    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    inside = vault / "10_Notes" / "ok.md"
    inside.write_text("# ok\n", encoding="utf-8")
    outside = tmp_path / "outside.md"
    outside.write_text("# outside\n", encoding="utf-8")

    # Warm the cache.
    assert NotePath.from_disk(vault, inside).rel == "10_Notes/ok.md"
    assert policy._resolved_root.cache_info().misses == 1

    with pytest.raises(VaultPathError):
        NotePath.from_disk(vault, outside)

    # And the warm cache was actually used for the refused call.
    assert policy._resolved_root.cache_info().misses == 1


def test_from_disk_rejects_a_traversal_spelling_after_cache_is_warm(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    (vault / "10_Notes" / "ok.md").write_text("# ok\n", encoding="utf-8")
    NotePath.from_disk(vault, vault / "10_Notes" / "ok.md")  # warm

    with pytest.raises(VaultPathError):
        NotePath.from_disk(vault, vault / "10_Notes" / ".." / ".." / "escape.md")


@pytest.mark.skipif(
    os.name == "nt" and not hasattr(os, "symlink"),
    reason="symlinks unavailable",
)
def test_from_disk_refuses_a_symlink_escaping_the_root(tmp_path: Path) -> None:
    """The per-file resolve() is the symlink guard. A link inside the vault that
    points outside it must still be refused with the root cache warm."""
    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    target = tmp_path / "secret.md"
    target.write_text("# secret\n", encoding="utf-8")
    link = vault / "10_Notes" / "link.md"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("cannot create symlinks in this environment")

    with pytest.raises(VaultPathError):
        NotePath.from_disk(vault, link)


def test_note_list_still_goes_through_from_disk(tmp_path: Path, monkeypatch) -> None:
    """The service must keep calling ``NotePath.from_disk``: existing tests
    monkeypatch exactly that symbol to inject unaddressable on-disk names, and
    the cache lives *inside* it rather than replacing it."""
    vault = tmp_path / "vault"
    (vault / "00_Inbox/Web").mkdir(parents=True)
    (vault / "00_Inbox/Web/a.md").write_text("# a\n\nbody\n", encoding="utf-8")
    (vault / "00_Inbox/Web/b.md").write_text("# b\n\nbody\n", encoding="utf-8")
    state = tmp_path / "state"
    settings = Settings(
        vault_root=vault.resolve(),
        state_root=state,
        agent_label="test",
        rag_db=state / "index.db",
        audit_log=state / "logs" / "audit.jsonl",
        lock_dir=state / "locks",
        semantic_enabled=False,
    )
    registry, _ = build_registry(settings)

    calls: list[str] = []
    real = NotePath.from_disk

    def counting(root, file):
        calls.append(str(file))
        return real(root, file)

    monkeypatch.setattr(NotePath, "from_disk", staticmethod(counting))
    payload = dispatch("note_list", {"folder": "00_Inbox/Web"}, registry)

    assert payload.get("isError") is not True, payload
    assert len(calls) >= 2, "note_list must derive every entry through from_disk"
    assert any(call.endswith("a.md") for call in calls)
