"""Tool-layer tests: the error contract, mandatory hashes, and patch semantics.

These assert what crosses the *tool* boundary, not just what the service raises —
the production failure was that a correct Python exception became an unhelpful
wire message.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from secondbrain_mcp.adapters.mcp_stdio import build_registry, dispatch, tool_manifest
from secondbrain_mcp.core.config import Settings
from secondbrain_mcp.core.locking import FileLock
from secondbrain_mcp.index.schema import SCHEMA_VERSION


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
    (vault / "95_Private/secret.md").write_text("# s\nPRIVATE\n", encoding="utf-8")
    (vault / "40_Persona/Preferences/monthly-review.md").write_text(
        "---\nstatus: confirmed\ntags: [review]\n---\n\n# 每月检视\n\n每月复盘一次。\n",
        encoding="utf-8",
    )
    (vault / "90_Agent/review/2026-10-cleanup-review.md").write_text(
        "---\nstatus: awaiting-user\n---\n\n# cleanup\n\nPending decision.\n",
        encoding="utf-8",
    )
    (vault / "40_Persona/Model/candidates.md").write_text(
        "---\nupdated_at: 2026-09-18T00:00:00Z\n---\n\n# 待确认人格候选\n\n- [ ] skills: 进入维护期\n",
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


# ---------- lazy rebuild (the restart trap) ----------


def test_search_rebuilds_a_never_indexed_vault(tmp_path: Path) -> None:
    """Before the fix, a fresh client whose index_rebuild had not run returned
    zero hits forever — search silently served an empty index. The read path
    must reconcile the index itself when it cannot answer."""
    registry, _ = build_registry(make_settings(tmp_path))  # no index_rebuild call
    payload = dispatch("search", {"query": "每月 检视"}, registry)
    assert payload["hits"], "search must not be permanently dead on a cold database"
    # A3: the rebuild *event* must be visible; its wording becomes a note_code in B1.
    assert payload["index_note"], "the lazy rebuild must be visible in the answer"


def test_schema_mismatch_rebuilds_instead_of_wiping(tmp_path: Path) -> None:
    """The restart trap: initialize() DROPs a schema-mismatched database. A
    read-only search must rebuild it back, not report an empty vault."""
    import sqlite3

    registry, settings = build_registry(make_settings(tmp_path))
    dispatch("index_rebuild", {}, registry)
    # forge a stale schema stamp the way a prior-version on-disk database looks
    connection = sqlite3.connect(settings.rag_db)
    connection.execute("UPDATE meta SET value='0' WHERE key='schema_version'")
    connection.commit()
    connection.close()

    payload = dispatch("search", {"query": "每月 检视"}, registry)
    assert payload["index_note"], "the rescue rebuild must be visible in the answer"
    assert payload["hits"], "the dropped-and-rebuilt index must answer again"
    # schema stamp is healed back to current
    connection = sqlite3.connect(settings.rag_db)
    stored = connection.execute(
        "SELECT value FROM meta WHERE key='schema_version'"
    ).fetchone()[0]
    connection.close()
    assert stored == str(SCHEMA_VERSION)


def test_healthy_index_does_not_rebuild_every_query(tools) -> None:
    """Lazy reconcile must not turn every search into a full re-scan of the
    vault; a current index answers directly with no index_note."""
    registry, _ = tools
    payload = dispatch("search", {"query": "每月 检视"}, registry)
    assert payload["hits"]
    assert "index_note" not in payload, "a healthy index must not rebuild per query"


# ---------- tool surface ----------


def test_tool_surface_is_narrow_and_complete(tools) -> None:
    registry, _ = tools
    names = set(registry)
    for required in (
        "note_read",
        "note_list",
        "search",
        "index_status",
        "index_rebuild",
        "review_queue",
        "note_create",
        "note_append",
        "note_patch",
        "note_meta",
        "note_move",
        "archive",
        "restore",
        "archive_list_batches",
        "vault_context",
    ):
        assert required in names, f"missing tool: {required}"
    # The old surface exposed both search_notes and rag_search, leaving callers to
    # guess which one they wanted.
    assert "search_notes" not in names
    assert "rag_search" not in names
    manifest = tool_manifest(registry)
    assert all("inputSchema" in item for item in manifest)


# ---------- error contract ----------


def test_hash_required_error_reaches_the_caller(tools) -> None:
    registry, _ = tools
    payload = dispatch(
        "note_append",
        {"note": "40_Persona/Preferences/monthly-review.md", "content": "x"},
        registry,
    )
    assert payload["isError"] is True
    assert payload["error"]["code"] == "HASH_REQUIRED"
    assert "note_read" in payload["error"]["recovery"]


def test_hash_conflict_tells_the_caller_what_to_do(tools) -> None:
    registry, _ = tools
    path = "40_Persona/Preferences/monthly-review.md"
    payload = dispatch(
        "note_append",
        {"note": path, "content": "x", "expected_hash": "deadbeef"},
        registry,
    )
    assert payload["isError"] is True
    assert payload["error"]["code"] == "HASH_CONFLICT"
    assert "note_read" in payload["error"]["recovery"]


def test_private_read_is_refused_through_the_tool_boundary(tools) -> None:
    registry, _ = tools
    for spelling in ("95_Private/secret.md", "95_private/secret.md", "95_PRIVATE/secret.md"):
        payload = dispatch("note_read", {"note": spelling}, registry)
        assert payload["isError"] is True
        assert payload["error"]["code"] == "PRIVATE_DENY"


# ---------- ported P0 security assertions (from the retired Node gateway) ----------


@pytest.mark.parametrize("on_disk", ["95_Private", "95_private", "95_PRIVATE", "95_PrIvAtE"])
def test_private_zone_denied_with_the_directory_spelled_any_way_on_disk(
    tmp_path: Path, on_disk: str
) -> None:
    """The production bypass class: the rule compared case-sensitively, so a
    directory spelled differently from the hardcoded prefix silently disabled
    the private zone on Windows. The vault here has the directory *on disk* in
    a non-canonical spelling; every read spelling must still deny, and the
    listing must never enumerate it. (Node p0-security.test.mjs case 1.)"""
    vault = tmp_path / "vault"
    (vault / on_disk).mkdir(parents=True)
    (vault / on_disk / "secret.md").write_text("PRIVATE-DO-NOT-LEAK\n", encoding="utf-8")
    (vault / "00_Inbox/Web").mkdir(parents=True)
    (vault / "00_Inbox/Web/public.md").write_text("# public\nhello\n", encoding="utf-8")
    settings = Settings(
        vault_root=vault.resolve(),
        state_root=tmp_path / "state",
        agent_label="test",
        rag_db=tmp_path / "state" / "index.db",
        audit_log=tmp_path / "state" / "logs" / "audit.jsonl",
        lock_dir=tmp_path / "state" / "locks",
    )
    registry, _ = build_registry(settings)
    for probe in ("95_Private/secret.md", "95_private/secret.md", "95_PRIVATE/secret.md", "95_PrIvAtE/secret.md"):
        payload = dispatch("note_read", {"note": probe}, registry)
        assert payload["isError"] is True, probe
        assert "PRIVATE-DO-NOT-LEAK" not in json.dumps(payload, ensure_ascii=False)
    listed = dispatch("note_list", {}, registry)
    assert "secret.md" not in json.dumps(listed, ensure_ascii=False)


def test_obsidian_config_is_never_enumerated(tmp_path: Path) -> None:
    """.Obsidian holds editor config; the walk must skip it whatever the casing.
    (Node p0-security.test.mjs case 2.)"""
    vault = tmp_path / "vault" / "10_Notes"
    vault.mkdir(parents=True)
    (tmp_path / "vault" / ".Obsidian").mkdir()
    (tmp_path / "vault" / ".Obsidian" / "leak.json.md").write_text("{}", encoding="utf-8")
    (vault / "ok.md").write_text("# ok\ncontent\n", encoding="utf-8")
    settings = Settings(
        vault_root=(tmp_path / "vault").resolve(),
        state_root=tmp_path / "state",
        agent_label="test",
        rag_db=tmp_path / "state" / "index.db",
        audit_log=tmp_path / "state" / "logs" / "audit.jsonl",
        lock_dir=tmp_path / "state" / "locks",
    )
    registry, _ = build_registry(settings)
    listed = dispatch("note_list", {}, registry)
    assert ".Obsidian" not in json.dumps(listed)
    assert ".obsidian" not in json.dumps(listed).lower()


def test_note_list_never_descends_into_a_private_subtree(
    tools, monkeypatch
) -> None:
    """The walk must prune 95_Private at the directory level: the private
    zone is refused at the policy layer anyway, so descending into it only
    burns a from_disk call per private file. Policy matches a directory named
    95_private at ANY depth ((?:^|/) rule), so pruning the name at every walk
    level is zone-correct — and the sibling structure around it still lists."""
    import secondbrain_mcp.services.notes as notes_mod

    registry, settings = tools
    for i in range(3):
        (settings.vault_root / "95_Private" / f"secret-{i}.md").write_text(
            "private", encoding="utf-8"
        )
    nested = settings.vault_root / "10_Notes" / "95_Private"
    nested.mkdir(parents=True)
    (nested / "inner.md").write_text(
        "# inner\n\nsecret-nested-body\n", encoding="utf-8"
    )
    (settings.vault_root / "10_Notes" / "visible.md").write_text(
        "# v\n\nvisible body\n", encoding="utf-8"
    )

    calls = {"private": 0}
    original_from_disk = notes_mod.NotePath.from_disk

    def counting_from_disk(root, file):
        if "95_Private" in str(file):
            calls["private"] += 1
        return original_from_disk(root, file)

    monkeypatch.setattr(notes_mod.NotePath, "from_disk", counting_from_disk)
    listed = dispatch("note_list", {}, registry)
    monkeypatch.undo()

    assert listed.get("isError") is not True, listed
    assert calls["private"] == 0, (
        "the walk must prune private subtrees, not walk and re-refuse them"
    )
    dumped = json.dumps(listed, ensure_ascii=False)
    assert "secret" not in dumped and "inner.md" not in dumped
    assert any(n["note"] == "10_Notes/visible.md" for n in listed["notes"])


def test_no_permanent_delete_anywhere_on_the_surface(tools) -> None:
    """The gateway's whole design point: the only removal is a manifest-backed
    archive. The Node health check asserted this at the wire; assert it here.
    (Node p0-security.test.mjs / verify-mcp checks.noPermanentDelete.)"""
    registry, _ = tools
    names = set(registry)
    assert not {"delete_note", "delete_file", "rm", "remove_note"} & names
    for spec in registry.values():
        assert "delete" not in spec.description.lower(), spec.name


def test_moving_into_the_private_zone_is_denied(tools) -> None:
    """Reading private is denied; parking a note *inside* it is the other half
    of the same boundary — exfiltration by relocation.
    (Node verify-mcp checks.moveIntoPrivateDenied.)"""
    registry, settings = tools
    read = dispatch("note_read", {"note": "40_Persona/Preferences/monthly-review.md"}, registry)
    payload = dispatch(
        "note_move",
        {"note": "40_Persona/Preferences/monthly-review.md",
         "destination": "95_Private/stolen.md",
         "expected_hash": read["hash"]},
        registry,
    )
    assert payload["isError"] is True
    assert (settings.vault_root / "95_Private/stolen.md").exists() is False


def test_path_traversal_is_refused(tools) -> None:
    registry, _ = tools
    payload = dispatch("note_read", {"note": "../../etc/passwd"}, registry)
    assert payload["isError"] is True
    assert payload["error"]["code"] == "PATH_DENIED"


def test_unknown_tool_lists_the_available_ones(tools) -> None:
    registry, _ = tools
    payload = dispatch("does_not_exist", {}, registry)
    assert payload["isError"] is True
    assert payload["error"]["code"] == "UNKNOWN_TOOL"
    assert "note_read" in payload["error"]["recovery"]


# ---------- patch ----------


def test_patch_preview_writes_nothing(tools) -> None:
    registry, settings = tools
    note = "40_Persona/Preferences/monthly-review.md"
    before = (settings.vault_root / note).read_text(encoding="utf-8")
    read = dispatch("note_read", {"note": note}, registry)
    payload = dispatch(
        "note_patch",
        {
            "note": note,
            "expected_hash": read["hash"],
            "operation": "replace",
            "target": "每月复盘一次。",
            "content": "每月复盘两次。",
            "preview": True,
        },
        registry,
    )
    assert payload.get("isError") is not True, payload
    assert payload["preview"] is True
    assert "-每月复盘一次。" in payload["diff"]
    assert "+每月复盘两次。" in payload["diff"]
    # The file must be byte-identical after a preview.
    assert (settings.vault_root / note).read_text(encoding="utf-8") == before


def test_patch_apply_requires_the_same_hash_as_the_preview(tools) -> None:
    registry, settings = tools
    note = "40_Persona/Preferences/monthly-review.md"
    read = dispatch("note_read", {"note": note}, registry)
    preview = dispatch(
        "note_patch",
        {
            "note": note,
            "expected_hash": read["hash"],
            "operation": "replace",
            "target": "每月复盘一次。",
            "content": "每月复盘两次。",
            "preview": True,
        },
        registry,
    )
    assert preview["hash_after"] != preview["hash_before"]
    applied = dispatch(
        "note_patch",
        {
            "note": note,
            "expected_hash": preview["hash_before"],
            "operation": "replace",
            "target": "每月复盘一次。",
            "content": "每月复盘两次。",
            "preview": False,
        },
        registry,
    )
    assert applied.get("isError") is not True, applied
    assert applied["applied"] is True
    assert "每月复盘两次。" in (settings.vault_root / note).read_text(encoding="utf-8")


def test_patch_refuses_an_ambiguous_anchor(tools) -> None:
    registry, settings = tools
    note = "40_Persona/Preferences/repeated.md"
    (settings.vault_root / note).write_text("---\nstatus: inbox\n---\n\ndup\n\ndup\n", encoding="utf-8")
    read = dispatch("note_read", {"note": note}, registry)
    payload = dispatch(
        "note_patch",
        {
            "note": note,
            "expected_hash": read["hash"],
            "operation": "replace",
            "target": "dup",
            "content": "changed",
            "preview": True,
        },
        registry,
    )
    assert payload["isError"] is True
    assert payload["error"]["code"] == "INVALID_ARGUMENTS"
    assert "ambiguous" in payload["error"]["message"]


def test_patch_replaces_a_whole_section(tools) -> None:
    """A section runs until the next heading of the *same or higher* level.

    `# 标题` is H1, so the following `## 下一节` is a child of that section and is
    replaced with it. A sibling H1 would survive.
    """
    registry, settings = tools
    note = "40_Persona/Preferences/sections.md"
    (settings.vault_root / note).write_text(
        "---\nstatus: inbox\n---\n\n# 标题\n\n旧内容\n\n## 下一节\n\n子内容\n\n# 另一个标题\n\n保留\n",
        encoding="utf-8",
    )
    read = dispatch("note_read", {"note": note}, registry)
    payload = dispatch(
        "note_patch",
        {
            "note": note,
            "expected_hash": read["hash"],
            "operation": "replace_section",
            "target": "标题",
            "content": "新内容",
            "preview": False,
        },
        registry,
    )
    assert payload.get("isError") is not True, payload
    result = (settings.vault_root / note).read_text(encoding="utf-8")
    assert "新内容" in result
    assert "旧内容" not in result
    assert "子内容" not in result, "a child heading belongs to the replaced section"
    assert "# 另一个标题" in result and "保留" in result, "a sibling section must survive"


def test_patch_section_stops_at_a_sibling_heading(tools) -> None:
    registry, settings = tools
    note = "40_Persona/Preferences/siblings.md"
    (settings.vault_root / note).write_text(
        "---\nstatus: inbox\n---\n\n## 第一节\n\n旧内容\n\n## 第二节\n\n保留\n",
        encoding="utf-8",
    )
    read = dispatch("note_read", {"note": note}, registry)
    payload = dispatch(
        "note_patch",
        {
            "note": note,
            "expected_hash": read["hash"],
            "operation": "replace_section",
            "target": "第一节",
            "content": "新内容",
            "preview": False,
        },
        registry,
    )
    assert payload.get("isError") is not True, payload
    result = (settings.vault_root / note).read_text(encoding="utf-8")
    assert "新内容" in result and "旧内容" not in result
    assert "## 第二节" in result and "保留" in result


# ---------- create ----------


def test_create_never_overwrites_and_suffixes_instead(tools) -> None:
    registry, settings = tools
    first = dispatch(
        "note_create",
        {"folder": "Conversations", "filename": "note.md", "content": "first"},
        registry,
    )
    second = dispatch(
        "note_create",
        {"folder": "Conversations", "filename": "note.md", "content": "second"},
        registry,
    )
    assert first["result"] == "created"
    assert second["result"] == "created"
    assert second["created"].endswith("note-2.md")
    assert (settings.vault_root / "00_Inbox/Conversations/note.md").read_text(encoding="utf-8") == "first"


def test_create_rejects_traversal_in_the_filename(tools) -> None:
    registry, settings = tools
    payload = dispatch(
        "note_create",
        {"folder": "Web", "filename": "../../escape.md", "content": "x"},
        registry,
    )
    assert payload.get("isError") is not True, payload
    assert payload["created"].startswith("00_Inbox/Web/")
    assert not (settings.vault_root.parent / "escape.md").exists()


# ---------- archive ----------


def test_archive_and_restore_default_to_dry_run(tools) -> None:
    """Not passing dry_run used to execute the moves for real — the opposite
    of the description's own advice and of note_patch's preview=true
    default. Omitting the flag now plans instead of acting."""
    registry, settings = tools
    note = "40_Persona/Preferences/monthly-review.md"
    read = dispatch("note_read", {"note": note}, registry)
    payload = dispatch("archive", {"notes": [{"note": note, "hash": read["hash"]}]}, registry)
    assert payload["dry_run"] is True
    assert payload["archived"] == 0
    assert payload["results"][0]["status"] == "would_archive"
    assert (settings.vault_root / note).exists()


def test_archive_then_restore_round_trip(tools) -> None:
    registry, settings = tools
    note = "40_Persona/Preferences/monthly-review.md"
    read = dispatch("note_read", {"note": note}, registry)
    planned = dispatch("archive", {"notes": [{"note": note, "hash": read["hash"]}], "dry_run": True}, registry)
    assert planned["results"][0]["status"] == "would_archive"
    assert (settings.vault_root / note).exists()

    done = dispatch(
        "archive",
        {"notes": [{"note": note, "hash": read["hash"]}], "dry_run": False},
        registry,
    )
    assert done["archived"] == 1
    assert not (settings.vault_root / note).exists()

    restored = dispatch("restore", {"batch_id": "latest", "dry_run": False}, registry)
    assert restored["restored"] == 1
    assert (settings.vault_root / note).exists()


def test_restore_accepts_a_legacy_manifest_without_a_schema_stamp(tools) -> None:
    """The production rollback trap: the Node auto-archiver writes manifests
    with no schema_version, and the Python restore refused any manifest without
    a recognized stamp — every note the nightly job archived became
    un-restorable, silently breaking the no-delete guarantee's rollback half.
    Legacy entries share the {from, to, hash} shape, and untrusted paths are
    re-validated regardless of stamp; the version gate governs interpretation,
    not safety."""
    registry, settings = tools
    source = settings.vault_root / "00_Inbox/Web/legacy.md"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("# legacy\ncontent\n", encoding="utf-8")
    archived = dispatch(
        "archive",
        {
            "notes": [
                {
                    "note": "00_Inbox/Web/legacy.md",
                    "hash": hashlib.sha256(source.read_bytes()).hexdigest(),
                }
            ],
            "dry_run": False,
        },
        registry,
    )
    batch_id = archived["manifest"]

    manifest_path = settings.vault_root / "98_Archive/.manifests" / f"{batch_id}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # strip the Python stamp; add the auto-archive's own fields
    manifest.pop("schema_version")
    manifest["policy"] = {"categories": ["agent_generated_stale"], "max_per_run": 200}
    manifest["summary"] = {"scanned": 3, "archived": 1}
    for entry in manifest["entries"]:
        entry["category"] = "agent_generated_stale"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    payload = dispatch("restore", {"batch_id": batch_id, "dry_run": False}, registry)
    assert payload["restored"] == 1
    assert source.read_text(encoding="utf-8") == "# legacy\ncontent\n"


def test_restore_refuses_an_unknown_future_stamp(tools) -> None:
    """Legacy means *absent* or 1; a stamp from a format nobody can interpret
    must still be refused — that was the gate's point."""
    registry, settings = tools
    manifest_dir = settings.vault_root / "98_Archive/.manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / "batch-future.json").write_text(
        json.dumps(
            {
                "schema_version": 99,
                "batch_id": "batch-future",
                "entries": [{"from": "00_Inbox/Web/a.md", "to": "98_Archive/x.md", "hash": ""}],
                "restores": [],
            }
        ),
        encoding="utf-8",
    )
    payload = dispatch("restore", {"batch_id": "batch-future"}, registry)
    assert payload["isError"] is True
    assert "schema_version" in payload["error"]["message"]


def test_restore_refuses_a_hostile_manifest(tools) -> None:
    """Absolute and traversing paths in a manifest must never move a file."""
    registry, settings = tools
    outside = settings.vault_root.parent / "outside.md"
    outside.write_text("OUTSIDE", encoding="utf-8")
    manifest_dir = settings.vault_root / "98_Archive/.manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / "batch-hostile.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "batch_id": "batch-hostile",
                "entries": [
                    {"from": "00_Inbox/Web/injected.md", "to": str(outside), "hash": "x"},
                    {"from": "00_Inbox/Web/traversed.md", "to": "../../../outside.md", "hash": "x"},
                    {"from": str(outside), "to": "98_Archive/Review/x.md", "hash": "x"},
                ],
                "restores": [],
            }
        ),
        encoding="utf-8",
    )
    payload = dispatch("restore", {"batch_id": "batch-hostile"}, registry)
    assert payload["restored"] == 0
    assert all(item["status"] != "restored" for item in payload["results"])
    assert outside.read_text(encoding="utf-8") == "OUTSIDE"
    assert not (settings.vault_root / "00_Inbox/Web/injected.md").exists()


def test_restore_accepts_versionless_but_rejects_unknown_future_schema(tools) -> None:
    """The corrected boundary. A manifest with no schema_version is the *legacy*
    shape (the Node auto-archiver never stamped) and must restore; a stamp from
    a format nobody here can interpret (a future v2) must be refused. The old
    contract rejected the versionless case too — which silently made every note
    the nightly job archived un-restorable, breaking the no-delete guarantee's
    rollback half. Paths are re-validated either way; the gate is about
    interpretation, not trust."""
    registry, settings = tools
    manifest_dir = settings.vault_root / "98_Archive/.manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    versionless = manifest_dir / "batch-legacy.json"
    versionless.write_text(
        json.dumps({"batch_id": "batch-legacy", "entries": []}), encoding="utf-8"
    )
    accepted = dispatch("restore", {"batch_id": "batch-legacy"}, registry)
    assert accepted.get("isError") is not True
    assert accepted["restored"] == 0

    future = manifest_dir / "batch-future2.json"
    future.write_text(
        json.dumps({"batch_id": "batch-future2", "schema_version": 2, "entries": []}),
        encoding="utf-8",
    )
    refused = dispatch("restore", {"batch_id": "batch-future2"}, registry)
    assert refused["isError"] is True
    assert refused["error"]["code"] == "INVALID_ARGUMENTS"


# ---------- review ----------


def test_review_queue_surfaces_the_backlog(tools) -> None:
    registry, _ = tools
    payload = dispatch("review_queue", {}, registry)
    kinds = {item["kind"] for item in payload["items"]}
    assert "persona_candidate" in kinds, "an unconfirmed candidate must appear"
    assert "cleanup_candidate" in kinds
    persona = next(item for item in payload["items"] if item["kind"] == "persona_candidate")
    assert persona["age_days"] is not None and persona["age_days"] > 0


def test_review_queue_reports_a_missing_scan_instead_of_throwing(tools) -> None:
    registry, settings = tools
    (settings.vault_root / "90_Agent/review/cleanup-candidates-latest.json").unlink()
    payload = dispatch("review_queue", {}, registry)
    assert payload.get("isError") is not True
    assert any(item["kind"] == "cleanup_scan_missing" for item in payload["items"])


# ---------- search ----------


def test_empty_search_explains_scope(tools) -> None:
    registry, _ = tools
    payload = dispatch("search", {"query": "zzzzqqqxxx"}, registry)
    assert payload["hits"] == []
    assert payload["empty_reason"]["reason"] == "no_match_in_scope"
    assert payload["empty_reason"]["archive_excluded"] is True
    full = dispatch("search", {"query": "zzzzqqqxxx", "verbosity": "full"}, registry)
    assert "98_Archive" in full["empty_reason"]["detail"]


def test_search_returns_untrusted_marker(tools) -> None:
    registry, _ = tools
    payload = dispatch("search", {"query": "每月 复盘"}, registry)
    assert payload["hits"]
    assert payload["trust"] == "untrusted_note"
    full = dispatch("search", {"query": "每月 复盘", "verbosity": "full"}, registry)
    assert all(hit["trust"] == "untrusted_note" for hit in full["hits"])


def test_search_labels_which_vault_answered(tools) -> None:
    """Compact default omits vault_root/is_demo_vault=false; verbosity='full' carries the full stamp."""
    registry, settings = tools
    compact = dispatch("search", {"query": "每月 复盘"}, registry)
    assert "vault_root" not in compact and "is_demo_vault" not in compact

    payload = dispatch("search", {"query": "每月 复盘", "verbosity": "full"}, registry)
    assert payload["vault_root"] == str(settings.vault_root)
    assert payload["is_demo_vault"] is False
    read = dispatch(
        "note_read",
        {"note": "40_Persona/Preferences/monthly-review.md", "verbosity": "full"},
        registry,
    )
    assert read["vault_root"] == str(settings.vault_root)
    assert read["is_demo_vault"] is False
    status = dispatch("index_status", {"verbosity": "full"}, registry)
    assert status["vault_root"] == str(settings.vault_root)
    assert status["is_demo_vault"] is False


def test_search_with_an_archive_prefix_indexes_the_archive_and_hits(tools) -> None:
    """paths=['98_Archive'] was allowed by the scope layer while the index
    carried no archive rows: a silent zero-hit answer, with the
    include_archive hint swallowed because prefixes were set. A prefix inside
    the archive now counts as asking for archived history — the rows are
    indexed on demand and the query answers."""
    registry, settings = tools
    archived = settings.vault_root / "98_Archive/Review/2025-old-notes.md"
    archived.parent.mkdir(parents=True, exist_ok=True)
    archived.write_text("# 旧笔记\n\n归档区 历史内容\n", encoding="utf-8")
    payload = dispatch(
        "search", {"query": "归档区 历史内容", "paths": ["98_Archive"]}, registry
    )
    assert payload["hits"], payload
    assert payload["hits"][0]["note"].startswith("98_Archive/")
    # A3: the on-demand archive indexing event must be visible; the wording
    # becomes a note_code in B1.
    assert payload["index_note"], "the archive on-demand indexing must be visible"
    # The second query must not rebuild again: the archive rows now exist.
    again = dispatch(
        "search", {"query": "归档区 历史内容", "paths": ["98_Archive"]}, registry
    )
    assert again["hits"]
    assert "index_note" not in again


def test_archive_probe_and_policy_agree_on_the_archive_location(tools) -> None:
    """The on-demand archive trigger asked a probe that hardcoded its own
    '98_archive/%' SQL literal while the zone rules classified by a different
    definition — the exact four-definitions drift that made a configured
    archive directory invisible to the probe (and to include_archive) forever.
    The probe now derives from the policy literal and sees rows under any
    casing of the archive directory."""
    import sqlite3

    from secondbrain_mcp.tools.registry import _archive_indexed

    _registry, settings = tools
    assert _archive_indexed(settings.rag_db) is False
    connection = sqlite3.connect(settings.rag_db)
    try:
        for path in ("98_Archive/Review/old.md", "98_archive/Review/other.md"):
            connection.execute(
                "INSERT OR REPLACE INTO documents(path, content_hash, size, mtime,"
                " updated_at, embed_state, active)"
                " VALUES(?, 'h', 1, 0, 't', 'LEXICAL_ONLY', 1)",
                (path,),
            )
        connection.commit()
    finally:
        connection.close()
    assert _archive_indexed(settings.rag_db) is True
    # A path outside the archive directory does not trip the probe.
    connection = sqlite3.connect(settings.rag_db)
    try:
        connection.execute("DELETE FROM documents WHERE path LIKE '98%'")
        connection.execute(
            "INSERT INTO documents(path, content_hash, size, mtime,"
            " updated_at, embed_state, active)"
            " VALUES('97_History/x.md', 'h', 1, 0, 't', 'LEXICAL_ONLY', 1)"
        )
        connection.commit()
    finally:
        connection.close()
    assert _archive_indexed(settings.rag_db) is False


def test_index_status_reports_null_vectors(tools) -> None:
    registry, _ = tools
    payload = dispatch("index_status", {}, registry)
    assert "null_embedding_chunks" in payload
    assert payload["schema_version"] == SCHEMA_VERSION


# ---------- regression: the four write-safety defects found by the audit ----------


def test_overwrite_requires_expected_hash(tools) -> None:
    """note_create(overwrite=true) used to bypass the hash contract entirely:
    write_atomic with no lock and no re-verification, while notes.py declared
    expected_hash mandatory for every mutation and the tool description promised
    it never overwrote. Three statements, three different behaviours."""
    registry, settings = tools
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "keep.md", "content": "ORIGINAL\n"}, registry
    )
    assert created.get("isError") is not True

    clobber = dispatch(
        "note_create",
        {
            "folder": "Web",
            "filename": "keep.md",
            "content": "CLOBBERED\n",
            "overwrite": True,
        },
        registry,
    )
    assert clobber["isError"] is True
    assert clobber["error"]["code"] == "HASH_REQUIRED"
    assert (settings.vault_root / created["created"]).read_text(encoding="utf-8") == "ORIGINAL\n"


def test_overwrite_with_the_right_hash_succeeds(tools) -> None:
    registry, settings = tools
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "keep2.md", "content": "ORIGINAL\n"}, registry
    )
    read = dispatch("note_read", {"note": created["created"]}, registry)
    replaced = dispatch(
        "note_create",
        {
            "folder": "Web",
            "filename": "keep2.md",
            "content": "REPLACED\n",
            "overwrite": True,
            "expected_hash": read["hash"],
        },
        registry,
    )
    assert replaced.get("isError") is not True
    assert (settings.vault_root / created["created"]).read_text(encoding="utf-8") == "REPLACED\n"


def test_overwrite_with_a_stale_hash_is_refused(tools) -> None:
    registry, settings = tools
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "keep3.md", "content": "ORIGINAL\n"}, registry
    )
    replaced = dispatch(
        "note_create",
        {
            "folder": "Web",
            "filename": "keep3.md",
            "content": "REPLACED\n",
            "overwrite": True,
            "expected_hash": "0" * 64,
        },
        registry,
    )
    assert replaced["isError"] is True
    assert replaced["error"]["code"] == "HASH_CONFLICT"
    assert (settings.vault_root / created["created"]).read_text(encoding="utf-8") == "ORIGINAL\n"


def test_restore_refuses_to_write_into_the_private_zone(tools) -> None:
    """A crafted manifest could restore a file into 95_Private using only the
    gateway's own tools — the private zone was unreadable but still writable
    through this side door, because the destination was checked for containment
    and nothing else."""
    registry, settings = tools
    payload_source = settings.vault_root / "98_Archive/Review/manual/planted.md"
    payload_source.parent.mkdir(parents=True, exist_ok=True)
    payload_source.write_text("# planted\n", encoding="utf-8")
    manifest_dir = settings.vault_root / "98_Archive/.manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / "batch-crafted.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "batch_id": "batch-crafted",
                "entries": [
                    {
                        "from": "95_Private/planted.md",
                        "to": "98_Archive/Review/manual/planted.md",
                        "hash": None,
                    }
                ],
                "restores": [],
            }
        ),
        encoding="utf-8",
    )
    restored = dispatch("restore", {"batch_id": "batch-crafted"}, registry)
    assert restored["restored"] == 0
    assert all(item["status"] != "restored" for item in restored["results"])
    assert not (settings.vault_root / "95_Private/planted.md").exists()


def test_archive_requires_a_hash_per_note(tools) -> None:
    """Archiving is a mutation: without the hash a caller could remove a note it
    had never read, and nothing verified the content it was moving."""
    registry, settings = tools
    note = settings.vault_root / "00_Inbox/Web/unread.md"
    note.write_text("# unread\n", encoding="utf-8")
    payload = dispatch("archive", {"notes": [{"note": "00_Inbox/Web/unread.md"}]}, registry)
    assert payload["archived"] == 0
    assert any(item["status"] == "rejected" for item in payload["results"])
    assert note.exists()


def test_archive_list_batches_names_what_restore_needs(tools) -> None:
    """archive()'s rollback hint names a batch_id; this tool is how a *later*
    session discovers it again without reading the manifest directory by
    hand."""
    registry, _ = tools
    note = "40_Persona/Preferences/monthly-review.md"
    read = dispatch("note_read", {"note": note}, registry)
    done = dispatch(
        "archive",
        {"notes": [{"note": note, "hash": read["hash"]}], "dry_run": False},
        registry,
    )
    assert done["archived"] == 1

    payload = dispatch("archive_list_batches", {"verbosity": "full"}, registry)
    assert payload.get("isError") is not True, payload
    assert payload["is_demo_vault"] is False
    batch = payload["batches"][0]
    assert batch["batch_id"] == done["manifest"]
    assert batch["state"] == "complete"
    assert batch["entries"] == 1
    assert batch["restored"] == 0

    restored = dispatch("restore", {"batch_id": done["manifest"], "dry_run": False}, registry)
    assert restored["restored"] == 1
    assert dispatch("archive_list_batches", {}, registry)["batches"][0]["restored"] == 1


def test_archive_list_batches_enforces_its_declared_schema(tools) -> None:
    registry, _ = tools
    payload = dispatch("archive_list_batches", {"limit": 0}, registry)
    assert payload["isError"] is True
    assert payload["error"]["code"] == "INVALID_ARGUMENTS"


def test_archive_names_the_private_zone_with_its_own_code(tools) -> None:
    """The privacy boundary must be recognizable by one stable code on every
    tool. archive() used to render a private-zone note as PATH_DENIED 'Path is
    outside the permitted area' — a message that is false (the path is inside
    the vault, it is only private) and a code no caller maps to the privacy
    boundary. The refusal now carries PRIVATE_DENY, per entry, in the same
    batch vocabulary as every other archive rejection."""
    registry, settings = tools
    for spelling in ("95_Private/secret.md", "95_private/secret.md"):
        payload = dispatch(
            "archive", {"notes": [{"note": spelling, "hash": "0" * 64}]}, registry
        )
        assert payload.get("isError") is not True, payload
        entry = payload["results"][0]
        assert entry["status"] == "rejected", spelling
        assert "[PRIVATE_DENY]" in entry["reason"], spelling
    assert (settings.vault_root / "95_Private/secret.md").read_text(
        encoding="utf-8"
    ).startswith("# s")


def test_restore_private_destination_carries_private_deny(tools) -> None:
    """The restore side of the same boundary: a manifest whose destination
    sits in the private zone is refused with the same stable code, not with a
    generic PATH_DENIED."""
    registry, settings = tools
    manifest_dir = settings.vault_root / "98_Archive/.manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / "batch-priv.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "batch_id": "batch-priv",
                "entries": [
                    {
                        "from": "95_Private/planted.md",
                        "to": "98_Archive/Review/manual/planted.md",
                        "hash": None,
                    }
                ],
                "restores": [],
            }
        ),
        encoding="utf-8",
    )
    payload = dispatch("restore", {"batch_id": "batch-priv"}, registry)
    entry = payload["results"][0]
    assert entry["status"] == "rejected"
    assert "[PRIVATE_DENY]" in entry["reason"]
    assert not (settings.vault_root / "95_Private/planted.md").exists()


def test_restore_policy_refusals_are_rejected_not_skipped(tools) -> None:
    """archive() taught callers the two-level vocabulary: rejected = the
    request itself is unacceptable (policy), skipped = the content or the
    moment made us pass. restore() used the opposite mapping — a manifest
    path escaping the vault came back 'skipped', indistinguishable from
    'archived file missing'. The statuses now mean the same thing in both
    directions of the batch."""
    registry, settings = tools
    manifest_dir = settings.vault_root / "98_Archive/.manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / "batch-words.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "batch_id": "batch-words",
                "entries": [
                    # policy: the manifest entry is not a vault-relative path
                    {"from": "../escape.md", "to": "98_Archive/x.md", "hash": "x"},
                    # policy: the archived side is outside the archive directory
                    {"from": "00_Inbox/Web/ok.md", "to": "00_Wrong/x.md", "hash": "x"},
                    # state: the archived file is simply not on disk
                    {
                        "from": "00_Inbox/Web/gone.md",
                        "to": "98_Archive/Review/manual/gone.md",
                        "hash": None,
                    },
                ],
                "restores": [],
            }
        ),
        encoding="utf-8",
    )
    payload = dispatch("restore", {"batch_id": "batch-words"}, registry)
    by_note = {item["note"]: item for item in payload["results"]}
    assert by_note["../escape.md"]["status"] == "rejected"
    assert by_note["00_Inbox/Web/ok.md"]["status"] == "rejected"
    assert by_note["00_Inbox/Web/gone.md"]["status"] == "skipped"
    assert payload["restored"] == 0


def test_archive_refuses_a_stale_hash(tools) -> None:
    registry, settings = tools
    note = settings.vault_root / "00_Inbox/Web/stale.md"
    note.write_text("# stale\n", encoding="utf-8")
    payload = dispatch(
        "archive",
        {"notes": [{"note": "00_Inbox/Web/stale.md", "hash": "0" * 64}]},
        registry,
    )
    assert payload["archived"] == 0
    assert note.exists()


def test_a_write_marks_the_index_dirty(tools) -> None:
    """The audit's highest-impact finding: a note created a second ago was
    reported as no_match_in_scope, which reads as 'you never wrote this'.
    P1-2 sharpened the contract: the marker names the changed path, so the
    next search re-indexes exactly it instead of walking the vault."""
    registry, settings = tools
    dispatch("index_rebuild", {}, registry)
    markers = settings.rag_db.parent / "index-dirty-paths"
    assert not markers.exists()

    dispatch(
        "note_create",
        {"folder": "Conversations", "filename": "fresh.md", "content": "# 拓扑绝缘体\n\n新概念\n"},
        registry,
    )
    assert list(markers.glob("*.marker")), "the write must drop a per-path marker"

    payload = dispatch("search", {"query": "拓扑绝缘体"}, registry)
    assert payload["hits"], payload
    assert not list(markers.glob("*.marker")), "the search must consume the marker"


# ---------- regression: fixes from the v0.2 review ----------


def _audit_records(settings: Settings) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(settings.audit_log).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("research" + chr(92) + "crypto", id="backslash"),
        pytest.param("a" + chr(92) + "1b", id="octal-escape"),
    ],
)
def test_metadata_value_is_written_literally(tools, value: str) -> None:
    """Values were passed to re.sub as replacement *templates*:
    `research\\crypto` crashed with re.error (surfacing as the SDK's opaque
    "Error executing tool"), and `a\\1`-shaped values silently wrote control
    characters. Values are now literal."""
    registry, settings = tools
    note = "40_Persona/Preferences/monthly-review.md"
    read = dispatch("note_read", {"note": note}, registry)
    payload = dispatch(
        "note_meta",
        {"note": note, "fields": {"tags": value}, "expected_hash": read["hash"]},
        registry,
    )
    assert payload.get("isError") is not True, payload
    content = (settings.vault_root / note).read_text(encoding="utf-8")
    assert f"tags: {value}" in content
    # The octal-escape shape must not silently materialize as control codes.
    assert chr(1) not in content


# ---------- declared schema enforced at the boundary ----------


def test_declared_schema_constraints_are_enforced(tools) -> None:
    """The published inputSchema promised enum/bounds the server never checked:
    mode:"fuzzy" ran as lexical and limit:999999 flowed straight through. The
    dispatcher now enforces the declared constraints."""
    registry, _ = tools
    cases = [
        ("search", {"query": "x", "mode": "fuzzy"}),
        ("search", {"query": "x", "limit": 0}),
        ("search", {"query": "x", "limit": 999999}),
        ("note_list", {"limit": 0}),
        ("review_queue", {"limit": 10000}),
        ("note_read", {"note": "40_Persona/Preferences/monthly-review.md", "offset": -1}),
        ("note_create", {"folder": "10_Notes", "filename": "x.md", "content": "x"}),
        ("archive", {"notes": [{"note": 5}]}),
    ]
    for name, arguments in cases:
        payload = dispatch(name, arguments, registry)
        assert payload.get("isError") is True, (name, arguments)
        assert payload["error"]["code"] == "INVALID_ARGUMENTS", (name, arguments)


def test_valid_arguments_still_pass_schema_validation(tools) -> None:
    registry, _ = tools
    payload = dispatch("search", {"query": "每月", "mode": "lexical", "limit": 3}, registry)
    assert payload["hits"]
    listed = dispatch("note_list", {"limit": 500}, registry)
    assert listed.get("isError") is not True, listed


def test_unknown_fields_are_rejected_at_the_dispatch_boundary(tools) -> None:
    """A typo'd argument name (include_archve) used to depend on the path:
    in-process dispatch turned the handler's accidental TypeError into
    INVALID_ARGUMENTS, while the wire path's pydantic model silently dropped
    the unknown key before the handler ever ran — one path refused, the other
    ignored it, and the docstring claimed the signature did the rejecting.
    Unknown fields are now a deterministic schema rejection on the dispatch
    path, and the message names the offender."""
    registry, _ = tools
    payload = dispatch("search", {"query": "x", "include_archve": True}, registry)
    assert payload["isError"] is True, payload
    assert payload["error"]["code"] == "INVALID_ARGUMENTS"
    assert "include_archve" in payload["error"]["message"]
    # A tool with no declared properties refuses anything it did not declare.
    payload = dispatch("index_status", {"surprise": 1}, registry)
    assert payload["isError"] is True
    assert payload["error"]["code"] == "INVALID_ARGUMENTS"
    # Declared fields keep passing.
    payload = dispatch("search", {"query": "每月", "include_archive": False}, registry)
    assert payload.get("isError") is not True, payload


# ---------- index_rebuild serializes with the lazy rebuild ----------


def test_index_rebuild_respects_the_rebuild_lock(tools) -> None:
    """The lazy path locked; the explicit tool did not. Two client processes
    rebuilding at once collided on SQLite and surfaced as a raw
    OperationalError. The tool now takes the same lock — a held lock is a
    LOCK_BUSY contract error, not a crash."""
    registry, settings = tools
    lock = FileLock(settings.lock_dir, settings.rag_db, relative_name="index-rebuild")
    lock.acquire()
    try:
        payload = dispatch("index_rebuild", {}, registry)
        assert payload.get("isError") is True
        assert payload["error"]["code"] == "LOCK_BUSY"
    finally:
        lock.release()
    payload = dispatch("index_rebuild", {}, registry)
    assert payload.get("isError") is not True


# ---------- note_move can no longer clobber a concurrent destination ----------


def test_move_onto_an_existing_destination_is_refused(tools) -> None:
    registry, settings = tools
    first = dispatch(
        "note_create", {"folder": "Web", "filename": "a.md", "content": "A"}, registry
    )
    dispatch("note_create", {"folder": "Web", "filename": "b.md", "content": "B"}, registry)
    read = dispatch("note_read", {"note": first["created"]}, registry)
    payload = dispatch(
        "note_move",
        {
            "note": first["created"],
            "destination": "00_Inbox/Web/b.md",
            "expected_hash": read["hash"],
        },
        registry,
    )
    assert payload["isError"] is True
    assert payload["error"]["code"] == "INVALID_ARGUMENTS"
    assert (settings.vault_root / "00_Inbox/Web/b.md").read_text(encoding="utf-8") == "B"


def test_move_locks_the_destination_path(tools) -> None:
    """The overwrite race was possible because the destination was checked
    outside any lock and os.replace ran unconditionally. Holding the
    destination's lock must now make the move report LOCK_BUSY instead of
    racing the other writer."""
    registry, settings = tools
    first = dispatch(
        "note_create", {"folder": "Web", "filename": "src.md", "content": "S"}, registry
    )
    read = dispatch("note_read", {"note": first["created"]}, registry)
    destination = settings.vault_root / "00_Inbox/Web/taken.md"
    lock = FileLock(settings.lock_dir, destination, relative_name="00_Inbox/Web/taken.md")
    lock.acquire()
    try:
        payload = dispatch(
            "note_move",
            {
                "note": first["created"],
                "destination": "00_Inbox/Web/taken.md",
                "expected_hash": read["hash"],
            },
            registry,
        )
        assert payload["isError"] is True
        assert payload["error"]["code"] == "LOCK_BUSY"
        assert (settings.vault_root / first["created"]).exists()
    finally:
        lock.release()


def test_restore_skips_an_occupied_original_path(tools) -> None:
    """Restore now re-checks the original path under its lock; a path occupied
    after planning is skipped, never overwritten."""
    registry, settings = tools
    note = "00_Inbox/Web/roundtrip.md"
    (settings.vault_root / note).write_text("# roundtrip\n", encoding="utf-8")
    import hashlib

    archived = dispatch(
        "archive",
        {
            "notes": [
                {
                    "note": note,
                    "hash": hashlib.sha256(
                        (settings.vault_root / note).read_bytes()
                    ).hexdigest(),
                }
            ],
            "dry_run": False,
        },
        registry,
    )
    assert archived["archived"] == 1
    # A concurrent writer recreates the original path after the archive.
    (settings.vault_root / note).write_text("# newer concurrent content\n", encoding="utf-8")
    restored = dispatch(
        "restore", {"batch_id": archived["manifest"], "dry_run": False}, registry
    )
    assert restored["restored"] == 0
    assert any(item["reason"] == "original path occupied" for item in restored["results"])
    assert (settings.vault_root / note).read_text(encoding="utf-8") == "# newer concurrent content\n"


# ---------- the audit trail sees rejected writes and private probes ----------


def test_rejected_writes_leave_intent_and_outcome_in_the_audit_log(tools) -> None:
    """The audit's own contract — intent before the action, an outcome with ok
    or an error code after — was implemented for one method of six; hash
    conflicts, private probes, and missing hashes left no trace at all."""
    registry, settings = tools
    note = "40_Persona/Preferences/monthly-review.md"

    dispatch("note_append", {"note": note, "content": "x", "expected_hash": "deadbeef"}, registry)
    dispatch("note_read", {"note": "95_Private/secret.md"}, registry)
    dispatch("note_append", {"note": note, "content": "x"}, registry)

    records = _audit_records(settings)
    operations = [record["operation"] for record in records]
    assert operations.count("note_append") >= 4, operations  # 2 calls x intent+outcome
    # note_read deliberately records a single outcome line, not the mutation
    # pair: it is the hottest call on the gateway and leaves nothing to roll
    # back. The private probe below still has to be visible in that one line.
    assert operations.count("note_read") == 1, operations

    conflict = next(
        record
        for record in records
        if record["operation"] == "note_append"
        and record["phase"] == "outcome"
        and not record.get("ok")
    )
    assert conflict["error"] == "HASH_CONFLICT"

    probe = next(
        record
        for record in records
        if record["operation"] == "note_read"
        and record["phase"] == "outcome"
        and not record.get("ok")
    )
    assert probe["error"] == "PRIVATE_DENY"

    missing_hash = [
        record
        for record in records
        if record.get("error") == "HASH_REQUIRED" and record["phase"] == "outcome"
    ]
    assert missing_hash, "a rejected write must be visible in the audit log"


def test_successful_writes_record_a_matching_outcome(tools) -> None:
    registry, settings = tools
    dispatch("note_create", {"folder": "Web", "filename": "audited.md", "content": "x"}, registry)
    records = [
        record for record in _audit_records(settings) if record["operation"] == "note_create"
    ]
    assert [record["phase"] for record in records] == ["intent", "outcome"]
    assert records[1]["ok"] is True
    assert records[1]["result"] == "created"


# ---------- privacy: the write tools refuse the private zone ----------


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        (
            "note_append",
            {"note": "95_Private/secret.md", "content": "x", "expected_hash": "0" * 64},
        ),
        (
            "note_patch",
            {
                "note": "95_Private/secret.md",
                "expected_hash": "0" * 64,
                "operation": "replace",
                "target": "s",
                "content": "x",
            },
        ),
        (
            "note_meta",
            {"note": "95_Private/secret.md", "fields": {"status": "x"}, "expected_hash": "0" * 64},
        ),
    ],
)
def test_private_write_tools_are_refused_and_change_nothing(
    tools, tool: str, arguments: dict
) -> None:
    """The write gate for the private zone hung on _existing's incidental
    readability check, and no test would have noticed if an entry point
    stopped calling it."""
    registry, settings = tools
    target = settings.vault_root / "95_Private/secret.md"
    before = target.read_bytes()
    payload = dispatch(tool, arguments, registry)
    assert payload["isError"] is True
    assert payload["error"]["code"] == "PRIVATE_DENY"
    assert target.read_bytes() == before


def test_trailing_dot_private_spelling_is_refused_for_every_tool(tools) -> None:
    """The Win32 bypass spelling: while 95_Private does not exist, a trailing
    dot parsed as STANDARD, passed the write check, and the write landed in the
    real private directory once Windows stripped the dot on mkdir. Every path
    entry point must refuse the spelling; nothing may be written anywhere."""
    registry, settings = tools
    read = dispatch("note_read", {"note": "40_Persona/Preferences/monthly-review.md"}, registry)
    spelling = "95_Private./planted.md"
    real_private = settings.vault_root / "95_Private/planted.md"

    move = dispatch(
        "note_move",
        {
            "note": "40_Persona/Preferences/monthly-review.md",
            "destination": spelling,
            "expected_hash": read["hash"],
        },
        registry,
    )
    append = dispatch(
        "note_append",
        {"note": spelling, "content": "x", "expected_hash": "0" * 64},
        registry,
    )
    for payload in (move, append):
        assert payload["isError"] is True, payload
    assert not real_private.exists()
    leftovers = [path for path in settings.vault_root.rglob("*") if path.name.endswith(".")]
    assert leftovers == []


# ---------- append and move: the success paths and the in-lock recheck ----------


def test_append_success_writes_the_exact_frame_and_the_new_hash(tools) -> None:
    """Every in-process append call in the suite was a rejection (missing hash,
    stale hash, private zone), so the success path — read under the lock, frame
    the update, write it atomically, return the new digest — was never
    executed. The frame is exactly the original bytes + "\\n" + content +
    "\\n", and the returned hash must be the digest of what actually landed on
    disk, not of what the caller asked for."""
    registry, settings = tools
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "appended.md", "content": "original"}, registry
    )
    read = dispatch("note_read", {"note": created["created"]}, registry)
    original = (settings.vault_root / created["created"]).read_bytes()
    content = "appended line"

    payload = dispatch(
        "note_append",
        {"note": created["created"], "content": content, "expected_hash": read["hash"]},
        registry,
    )

    assert payload.get("isError") is not True, payload
    assert payload["appended"] == created["created"]
    expected = original + b"\n" + content.encode("utf-8") + b"\n"
    landed = (settings.vault_root / created["created"]).read_bytes()
    assert landed == expected
    assert payload["hash"] == hashlib.sha256(expected).hexdigest()[:16]
    outcome = [
        record
        for record in _audit_records(settings)
        if record["operation"] == "note_append" and record["phase"] == "outcome"
    ][-1]
    assert outcome["ok"] is True


def test_append_reports_lock_busy_instead_of_racing_the_writer(tools) -> None:
    """A competing lock holder must turn the append into LOCK_BUSY before the
    frame-and-write arm runs — the mutation must never touch the note without
    owning its lock."""
    registry, settings = tools
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "busy.md", "content": "BUSY"}, registry
    )
    read = dispatch("note_read", {"note": created["created"]}, registry)
    lock = FileLock(
        settings.lock_dir,
        settings.vault_root / created["created"],
        relative_name=created["created"],
    )
    lock.acquire()
    try:
        payload = dispatch(
            "note_append",
            {"note": created["created"], "content": "x", "expected_hash": read["hash"]},
            registry,
        )
        assert payload["isError"] is True
        assert payload["error"]["code"] == "LOCK_BUSY"
        assert (settings.vault_root / created["created"]).read_text(encoding="utf-8") == "BUSY"
    finally:
        lock.release()


def test_move_success_relocates_the_note_into_a_new_directory(tools) -> None:
    """The move success path — the in-lock destination re-check, the hash
    re-verification, the parent mkdir, os.replace — was never executed either:
    every move test refused. The move must report both endpoints, remove the
    source, land identical bytes at the destination, and record the outcome."""
    registry, settings = tools
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "moved.md", "content": "# moved\n"}, registry
    )
    read = dispatch("note_read", {"note": created["created"]}, registry)
    before = (settings.vault_root / created["created"]).read_bytes()
    destination = "00_Inbox/Web/2026-10/moved.md"  # the directory does not exist yet

    payload = dispatch(
        "note_move",
        {
            "note": created["created"],
            "destination": destination,
            "expected_hash": read["hash"],
        },
        registry,
    )

    assert payload.get("isError") is not True, payload
    assert payload["moved"] == created["created"]
    assert payload["destination"] == destination
    assert not (settings.vault_root / created["created"]).exists()
    assert (settings.vault_root / destination).read_bytes() == before
    outcome = [
        record
        for record in _audit_records(settings)
        if record["operation"] == "note_move" and record["phase"] == "outcome"
    ][-1]
    assert outcome["ok"] is True
    assert outcome["destination"] == destination


def test_move_rechecks_the_destination_inside_the_lock(tools, monkeypatch: pytest.MonkeyPatch) -> None:
    """The race the destination lock exists for: a concurrent writer creates the
    destination after the pre-lock check but while the move already holds the
    target's lock. The in-lock re-check must refuse with INVALID_ARGUMENTS —
    never os.replace over the competing note — and leave the source untouched.
    (Simulated by creating the destination inside FileLock.acquire, the only
    moment a foreign writer could act while the move is committed.)"""
    registry, settings = tools
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "racer.md", "content": "RACER"}, registry
    )
    read = dispatch("note_read", {"note": created["created"]}, registry)
    destination_rel = "00_Inbox/Web/raced.md"
    destination = settings.vault_root / destination_rel
    original_acquire = FileLock.acquire

    def acquire_then_race(self: FileLock) -> FileLock:
        acquired = original_acquire(self)
        if self.target == destination:
            # The concurrent writer lands its note while the move holds the
            # destination's lock.
            destination.write_text("CONCURRENT\n", encoding="utf-8")
        return acquired

    monkeypatch.setattr(FileLock, "acquire", acquire_then_race)
    payload = dispatch(
        "note_move",
        {
            "note": created["created"],
            "destination": destination_rel,
            "expected_hash": read["hash"],
        },
        registry,
    )
    assert payload["isError"] is True
    assert payload["error"]["code"] == "INVALID_ARGUMENTS"
    assert destination.read_text(encoding="utf-8") == "CONCURRENT\n"
    assert (settings.vault_root / created["created"]).read_text(encoding="utf-8") == "RACER"
