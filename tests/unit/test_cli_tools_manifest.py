"""The CLI's `tools` command printed its manifest and then crashed.

``tool_manifest`` returns a JSON *list* (the 14 tool specs), but the shared
tail called ``payload.get("isError")`` on it, so `secondbrain tools` died with
``AttributeError: 'list' object has no attribute 'get'`` after the output was
already on stdout — a 1-line fix that a caller scripting the manifest had to
work around. The manifest is a success by definition.
"""

from __future__ import annotations

import json
from pathlib import Path

from secondbrain_mcp.adapters import cli

EXPECTED_TOOL_COUNT = 15


def _vault(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    for rel in ("00_Inbox/Web", "10_Notes", "98_Archive"):
        (vault / rel).mkdir(parents=True, exist_ok=True)
    (vault / "10_Notes/note.md").write_text("# n\n\nbody\n", encoding="utf-8")
    return vault


def test_tools_command_prints_a_valid_manifest_and_exits_zero(
    tmp_path: Path, capsys
) -> None:
    vault = _vault(tmp_path)

    code = cli.main(["--vault", str(vault), "tools"])

    assert code == 0, "the tools command is a success; it must not exit non-zero"
    captured = capsys.readouterr()
    manifest = json.loads(captured.out)
    assert isinstance(manifest, list), "the manifest is a JSON list of tool specs"
    assert len(manifest) == EXPECTED_TOOL_COUNT, (
        f"the published surface is {EXPECTED_TOOL_COUNT} tools, got {len(manifest)}"
    )
    names = {entry["name"] for entry in manifest}
    assert "search" in names and "note_read" in names and "archive" in names
    for entry in manifest:
        assert set(entry) == {"name", "description", "inputSchema"}
        assert entry["inputSchema"]["type"] == "object"


def test_tools_command_works_against_the_bundled_demo_vault(capsys) -> None:
    """The documented invocation names no vault at all; it must work from the
    repo checkout's demo vault too."""
    code = cli.main(["tools"])

    assert code == 0
    manifest = json.loads(capsys.readouterr().out)
    assert isinstance(manifest, list) and len(manifest) == EXPECTED_TOOL_COUNT
