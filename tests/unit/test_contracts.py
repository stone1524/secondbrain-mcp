"""Contract-layer gate: every tool's response model exists and holds the real payload.

RED baseline (2026-11-21): at the time this file was written, neither the
``secondbrain_mcp.contracts`` module nor ``ToolSpec.output_model`` existed, so
``test_every_tool_declares_response_model`` must fail first. The rest of the
file pins the shape contract the models must reproduce — conditional keys per
arm, the error envelope, and pydantic-parse-success for real dispatch results
(the parse IS the shape check: no prose is asserted here).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import BaseModel

from secondbrain_mcp.adapters.mcp_stdio import build_registry, dispatch
from secondbrain_mcp.contracts import ErrorEnvelope
from secondbrain_mcp.core.config import Settings


def make_settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    for relative in (
        "00_Inbox/Web",
        "00_Inbox/Conversations",
        "40_Persona/Model",
        "40_Persona/Preferences",
        "90_Agent/review",
        "95_Private",
        "98_Archive",
    ):
        (vault / relative).mkdir(parents=True, exist_ok=True)
    (vault / "40_Persona/Preferences/monthly-review.md").write_text(
        "---\nstatus: confirmed\n---\n\n# 每月检视\n\n每月复盘一次。\n",
        encoding="utf-8",
    )
    (vault / "40_Persona/Model/candidates.md").write_text(
        "---\nupdated_at: 2026-09-18T00:00:00Z\n---\n\n# 候选\n\n- [ ] skills: x\n",
        encoding="utf-8",
    )
    (vault / "90_Agent/review/cleanup-candidates-latest.json").write_text(
        json.dumps(
            {
                "generated_at": "2026-10-19T06:35:33Z",
                "candidates": [
                    {"category": "agent_generated_stale", "note": "90_Agent/x.md", "reason": "stale"}
                ],
            }
        ),
        encoding="utf-8",
    )
    state = tmp_path / "state"
    return Settings(
        vault_root=vault.resolve(),
        state_root=state,
        agent_label="test",
        rag_db=state / "index.db",
        audit_log=state / "logs" / "gateway-audit.jsonl",
        lock_dir=state / "locks",
    )


@pytest.fixture()
def tools(tmp_path: Path):
    registry, settings = build_registry(make_settings(tmp_path))
    dispatch("index_rebuild", {}, registry)
    return registry, settings


def test_every_tool_declares_response_model(tools) -> None:
    """A1: each of the 14 tools carries a pydantic response contract."""
    registry, _ = tools
    assert len(registry) == 15
    for name, spec in registry.items():
        assert isinstance(getattr(spec, "output_model", None), type), (
            f"{name} has no output_model"
        )
        assert issubclass(spec.output_model, BaseModel), f"{name}.output_model is not a pydantic model"


def test_error_envelope_parses_gateway_and_unknown_tool_arms(tools) -> None:
    """The cross-tool error body is a contract too: isError + error{code, message,
    recovery} parse through one envelope on every arm that renders them."""
    registry, _ = tools
    refused = dispatch(
        "note_append",
        {"note": "40_Persona/Preferences/monthly-review.md", "content": "x"},
        registry,
    )
    assert refused["isError"] is True
    envelope = ErrorEnvelope.model_validate(refused)
    assert envelope.error.code == "HASH_REQUIRED"
    assert envelope.error.recovery is not None

    unknown = dispatch("no_such_tool", {}, registry)
    parsed = ErrorEnvelope.model_validate(unknown)
    assert parsed.error.code == "UNKNOWN_TOOL"


def test_success_results_parse_through_each_contract(tools) -> None:
    """Parse-success is the shape check: run one healthy call per tool and let
    each tool's own model validate the real dispatch result."""
    registry, _ = tools
    note = "40_Persona/Preferences/monthly-review.md"

    exercised = {
        "note_read": dispatch("note_read", {"note": note}, registry),
        "note_list": dispatch("note_list", {}, registry),
        "search": dispatch("search", {"query": "每月 复盘"}, registry),
        "index_status": dispatch("index_status", {}, registry),
        "index_rebuild": dispatch("index_rebuild", {}, registry),
        "review_queue": dispatch("review_queue", {}, registry),
        "vault_context": dispatch("vault_context", {}, registry),
    }
    created = dispatch(
        "note_create",
        {"folder": "Web", "filename": "contract.md", "content": "---\nstatus: inbox\n---\n\n# body\n"},
        registry,
    )
    read = dispatch("note_read", {"note": created["created"]}, registry)
    appended = dispatch(
        "note_append", {"note": created["created"], "content": "tail", "expected_hash": read["hash"]},
        registry,
    )
    preview = dispatch(
        "note_patch",
        {
            "note": created["created"],
            "expected_hash": appended["hash"],
            "operation": "replace",
            "target": "body",
            "content": "replaced",
            "preview": True,
        },
        registry,
    )
    applied = dispatch(
        "note_patch",
        {
            "note": created["created"],
            "expected_hash": appended["hash"],
            "operation": "replace",
            "target": "body",
            "content": "replaced",
            "preview": False,
        },
        registry,
    )
    meta = dispatch(
        "note_meta",
        {"note": created["created"], "fields": {"status": "inbox"}, "expected_hash": applied["hash"]},
        registry,
    )
    moved = dispatch(
        "note_move",
        {
            "note": created["created"],
            "destination": "00_Inbox/Conversations/contract.md",
            "expected_hash": meta["hash"],
        },
        registry,
    )
    dry = dispatch(
        "archive",
        {"notes": [{"note": moved["destination"], "hash": meta["hash"]}], "dry_run": True},
        registry,
    )
    archived = dispatch(
        "archive",
        {"notes": [{"note": moved["destination"], "hash": meta["hash"]}], "dry_run": False},
        registry,
    )
    restored = dispatch("restore", {"batch_id": archived["manifest"], "dry_run": False}, registry)
    exercised.update(
        {
            "note_create": created,
            "note_append": appended,
            "note_patch": preview,
            "note_meta": meta,
            "note_move": moved,
            "archive": dry,
            "restore": restored,
            "archive_list_batches": dispatch("archive_list_batches", {}, registry),
        }
    )

    for name, result in exercised.items():
        assert not result.get("isError"), f"{name} returned an error arm: {result}"
        registry[name].output_model.model_validate(result)


def test_conditional_keys_per_arm(tools) -> None:
    """The shape contract: which keys each arm carries. Presence/absence is
    contractual (A2's structuredContent must reproduce it), prose is not."""
    registry, settings = tools
    note = "40_Persona/Preferences/monthly-review.md"

    read = dispatch("note_read", {"note": note}, registry)
    assert set(read) == {"note", "content", "hash", "trust"}
    read_full = dispatch("note_read", {"note": note, "verbosity": "full"}, registry)
    assert set(read_full) == {
        "note",
        "content",
        "offset",
        "total_length",
        "truncated",
        "hash",
        "trust",
        "vault_root",
        "is_demo_vault",
    }
    assert read_full["vault_root"] == str(settings.vault_root)

    listed = dispatch("note_list", {}, registry)
    assert "vault_root" not in listed and "is_demo_vault" not in listed

    found = dispatch("search", {"query": "每月 复盘"}, registry)
    assert "empty_reason" not in found and "diagnostics" not in found
    found_full = dispatch("search", {"query": "每月 复盘", "verbosity": "full"}, registry)
    assert "empty_reason" not in found_full and found_full["diagnostics"]

    empty = dispatch("search", {"query": "zzzqqqxxx"}, registry)
    assert empty["empty_reason"]["reason"] == "no_match_in_scope"
    assert empty["empty_reason"]["archive_excluded"] is True
    empty_full = dispatch("search", {"query": "zzzqqqxxx", "verbosity": "full"}, registry)
    assert empty_full["empty_reason"]["scope"]["include_archive"] is False

    status = dispatch("index_status", {}, registry)
    assert "index_note" not in status, "a healthy index carries no index_note"

    preview = dispatch(
        "note_patch",
        {
            "note": note,
            "expected_hash": dispatch("note_read", {"note": note}, registry)["hash"],
            "operation": "replace",
            "target": "每月复盘一次。",
            "content": "每月复盘两次。",
            "preview": True,
        },
        registry,
    )
    assert "requires_confirmation" in preview and "applied" not in preview
    assert "hash" not in preview

    applied = dispatch(
        "note_patch",
        {
            "note": note,
            "expected_hash": dispatch("note_read", {"note": note}, registry)["hash"],
            "operation": "replace",
            "target": "每月复盘一次。",
            "content": "每月复盘两次。",
            "preview": False,
        },
        registry,
    )
    assert "applied" in applied and "operation" not in applied
    assert "hash_before" not in applied

    read_again = dispatch("note_read", {"note": note}, registry)
    dry = dispatch("archive", {"notes": [{"note": note, "hash": read_again["hash"]}], "dry_run": True}, registry)
    assert dry["manifest"] is None and "rollback" not in dry
    done = dispatch("archive", {"notes": [{"note": note, "hash": read_again["hash"]}], "dry_run": False}, registry)
    assert done["manifest"] and "rollback" not in done
    # Full verbosity retains the explicit rollback string
    restored = dispatch("restore", {"batch_id": done["manifest"], "dry_run": False}, registry)
    assert restored["restored"] == 1
    read_third = dispatch("note_read", {"note": note}, registry)
    done_full = dispatch(
        "archive",
        {"notes": [{"note": note, "hash": read_third["hash"]}], "dry_run": False, "verbosity": "full"},
        registry,
    )
    assert done_full["manifest"] and done_full["rollback"].startswith("restore(batch_id=")
