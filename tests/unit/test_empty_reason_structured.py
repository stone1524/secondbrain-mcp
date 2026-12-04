"""empty_reason must describe the query that was actually run.

A filter-only query (``query=''`` plus a structured filter) runs no keyword
search and no vector search: the filters alone decide the result set. The
generic "No keyword matches. Semantic ranking is disabled..." detail described
a search that never happened and pointed the caller at rewording a query they
never wrote, instead of at the filter that cannot match.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from secondbrain_mcp.adapters.mcp_stdio import build_registry, dispatch
from secondbrain_mcp.core.config import Settings


def _make_vault(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    for rel in ("00_Inbox/Web", "10_Notes"):
        (vault / rel).mkdir(parents=True, exist_ok=True)
    (vault / "10_Notes/pcb.md").write_text(
        "---\nstatus: confirmed\ntype: standard\ntags: [pcb, hardware]\n---\n\n"
        "# PCB 标准\n\n硬件与原理图规范。\n",
        encoding="utf-8",
    )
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


@pytest.fixture()
def tools(tmp_path: Path):
    registry, settings = build_registry(_make_vault(tmp_path))
    dispatch("index_rebuild", {}, registry)
    return registry, settings


def test_structured_only_empty_reason_names_the_filters(tools) -> None:
    """query='' + tags: compact reports no_match_filters + filters dict; full reports prose detail."""
    registry, _ = tools

    compact = dispatch("search", {"query": "", "tags": ["nonexistent-tag-xyz"]}, registry)
    assert compact.get("isError") is not True, compact
    assert compact["hits"] == []
    assert compact["empty_reason"]["reason"] == "no_match_filters"
    assert compact["empty_reason"]["filters"] == {"tags": ["nonexistent-tag-xyz"]}
    assert compact["empty_reason"]["archive_excluded"] is True

    payload = dispatch(
        "search",
        {"query": "", "tags": ["nonexistent-tag-xyz"], "verbosity": "full"},
        registry,
    )
    assert payload.get("isError") is not True, payload
    assert payload["hits"] == []
    reason = payload["empty_reason"]
    assert reason["reason"] == "no_match_in_scope"
    assert "No notes matched the structured filters" in reason["detail"]
    assert "tags=[nonexistent-tag-xyz]" in reason["detail"]
    assert "No keyword matches" not in reason["detail"]


def test_structured_only_empty_reason_lists_every_applied_filter(tools) -> None:
    registry, _ = tools

    payload = dispatch(
        "search",
        {
            "query": "   ",
            "tags": ["pcb"],
            "status": "archived",
            "note_type": "standard",
            "links_to": "10_Notes/pcb.md",
            "verbosity": "full",
        },
        registry,
    )

    assert payload["hits"] == []
    detail = payload["empty_reason"]["detail"]
    for fragment in (
        "tags=[pcb]",
        "status=archived",
        "note_type=standard",
        "links_to=10_Notes/pcb.md",
    ):
        assert fragment in detail, detail
    assert "No keyword matches" not in detail


def test_structured_only_empty_reason_offers_filter_appropriate_suggestions(tools) -> None:
    registry, _ = tools

    payload = dispatch(
        "search", {"query": "", "status": "archived", "verbosity": "full"}, registry
    )

    suggestions = " ".join(payload["empty_reason"]["suggestions"])
    assert "note_list(include_tags=true)" in suggestions
    assert "include_archive=true" in suggestions
    assert "Broaden the query wording" not in suggestions


def test_structured_only_empty_reason_keeps_the_archive_hint(tools) -> None:
    registry, _ = tools

    payload = dispatch(
        "search",
        {"query": "", "tags": ["nonexistent-tag-xyz"], "verbosity": "full"},
        registry,
    )

    assert "98_Archive" in payload["empty_reason"]["detail"]
    assert payload["empty_reason"]["scope"]["include_archive"] is False


def test_keyword_empty_reason_is_unchanged(tools) -> None:
    """The non-structured arm keeps its wording in verbosity='full'."""
    registry, _ = tools

    payload = dispatch("search", {"query": "zzzzqqqxxx", "verbosity": "full"}, registry)

    assert payload["hits"] == []
    detail = payload["empty_reason"]["detail"]
    assert detail.startswith("No keyword matches")
    assert "structured filters" not in detail
    assert "Broaden the query wording" in payload["empty_reason"]["suggestions"]
