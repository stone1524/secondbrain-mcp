"""Adversarial tests for the core policy layer.

Every case here corresponds to a defect observed in the production system or in
the v0.1 package. They are written to fail loudly if the defect returns.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest

from secondbrain_mcp.core.audit import AuditLog, audited
from secondbrain_mcp.core.errors import GatewayError, HashConflict
from secondbrain_mcp.core.locking import FileLock, LockConflictError
from secondbrain_mcp.core.policy import (
    IndexDecision,
    NotePath,
    PrivateNoteError,
    VaultPathError,
    Zone,
    in_default_scope,
    index_decision,
    read_allowed,
    scope_prefixes_allows,
    zone_of,
)


@pytest.mark.parametrize(
    "spelling",
    ["95_Private", "95_private", "95_PRIVATE", "95_PrIvAtE", "95_privATe"],
)
def test_every_casing_of_the_private_zone_is_private(spelling: str) -> None:
    """The production bug: isPrivate compared case-sensitively, so an on-disk
    '95_private' directory was readable through the gateway on Windows."""
    assert zone_of(f"{spelling}/Persona/personality.json") is Zone.PRIVATE
    assert read_allowed(f"{spelling}/Persona/personality.json") is False
    assert index_decision(f"{spelling}/anything.md") is IndexDecision.SKIP


@pytest.mark.parametrize("spelling", [".obsidian", ".Obsidian", ".OBSIDIAN"])
def test_obsidian_config_is_never_readable(spelling: str) -> None:
    assert zone_of(f"{spelling}/app.json.md") is Zone.PRIVATE
    assert index_decision(f"{spelling}/x.md") is IndexDecision.SKIP


@pytest.mark.parametrize("spelling", ["98_Archive", "98_archive", "98_ARCHIVE"])
def test_archive_is_case_insensitive_and_not_in_default_scope(spelling: str) -> None:
    assert zone_of(f"{spelling}/Review/old.md") is Zone.ARCHIVE
    assert in_default_scope(f"{spelling}/Review/old.md") is False


def test_nested_private_directory_is_caught_at_any_depth() -> None:
    """A private folder nested deeper than the vault root must not become a hole."""
    assert zone_of("30_Resources/95_private/leak.md") is Zone.PRIVATE


def test_auxiliary_areas_are_indexed_and_in_default_scope() -> None:
    """90_Agent used to be excluded from default results. On the live vault that
    was 19 of 44 documents — including the densest technical note — so a rule
    meant to keep ops noise out was hiding the answers."""
    assert zone_of("90_Agent/research/x.md") is Zone.AUXILIARY
    assert index_decision("90_Agent/research/x.md") is IndexDecision.INDEX
    assert in_default_scope("90_Agent/research/x.md") is True


def test_explicit_prefix_never_reaches_private_but_folds_case() -> None:
    assert scope_prefixes_allows("90_Agent/research/x.md", ["90_Agent"]) is True
    # Prefix matching folds case, like every other path decision in the system.
    assert scope_prefixes_allows("90_Agent/research/x.md", ["90_agent"]) is True
    assert scope_prefixes_allows("10_Notes/a.md", ["10_notes/"]) is True
    # No prefix list can reach the private zone.
    assert scope_prefixes_allows("95_Private/x.md", ["95_Private", ""]) is False
    assert scope_prefixes_allows("95_private/x.md", ["95_private"]) is False


def test_generated_views_are_never_retrievable() -> None:
    """An aggregate index repeats every note's title, so it matches almost any
    query and then out-ranks the note it was listing. It must not be indexed."""
    assert index_decision("40_Persona/Model/audit.md") is IndexDecision.SKIP
    assert index_decision("40_Persona/Model/candidates.md") is IndexDecision.SKIP
    assert index_decision("30_Resources/FileIndex/auto-knowledge-index.md") is IndexDecision.SKIP


def test_archive_location_has_one_definition() -> None:
    """The archive dirname used to be hardcoded in four places (zone rule,
    scope vocabulary, the registry's SQL probe, the services' default). A
    rename through SB_ARCHIVE_DIRNAME moved the archive on disk while the
    policy kept classifying 98_archive — archived history fell out of the
    zone rules and into default answers, silently. The literal now lives in
    policy alone; every consumer derives from it."""
    import dataclasses

    from secondbrain_mcp.core.config import Settings
    from secondbrain_mcp.core.policy import (
        ARCHIVE_DIRNAME,
        ARCHIVE_DIRNAME_KEY,
        archive_scope_requested,
    )
    from secondbrain_mcp.services.archive import ArchiveService

    def field_default(cls, name):
        return next(field for field in dataclasses.fields(cls) if field.name == name).default

    assert ARCHIVE_DIRNAME_KEY == ARCHIVE_DIRNAME.replace("\\", "/").strip("/").lower()
    # The zone rule and the scope vocabulary classify by the same literal...
    assert zone_of(f"{ARCHIVE_DIRNAME}/Review/old.md") is Zone.ARCHIVE
    assert archive_scope_requested([f"{ARCHIVE_DIRNAME}/Review"]) is True
    assert archive_scope_requested(["97_History"]) is False
    # ...and the dataclass defaults carry the policy literal, not their own.
    assert field_default(ArchiveService, "archive_dirname") == ARCHIVE_DIRNAME
    assert field_default(Settings, "archive_dirname") == ARCHIVE_DIRNAME


def test_fileindex_is_lexical_only() -> None:
    assert zone_of("30_Resources/FileIndex/stub.md") is Zone.LEXICAL_ONLY
    assert index_decision("30_Resources/FileIndex/stub.md") is IndexDecision.LEXICAL_ONLY


def test_standard_note_is_standard() -> None:
    assert zone_of("40_Persona/Preferences/monthly-review.md") is Zone.STANDARD
    assert in_default_scope("40_Persona/Preferences/monthly-review.md") is True


# ---------- NotePath containment ----------


def test_notepath_rejects_absolute_and_traversal(tmp_path: Path) -> None:
    for bad in ["/etc/passwd", "C:/Windows/system32", "C:relative", "../outside.md", "a/../../b.md", ""]:
        with pytest.raises(VaultPathError):
            NotePath.parse(tmp_path, bad)


def test_notepath_containment_survives_case_variation(tmp_path: Path) -> None:
    (tmp_path / "95_Private").mkdir()
    note = NotePath.parse(tmp_path, "95_private/secret.md")
    assert note.zone is Zone.PRIVATE
    with pytest.raises(PrivateNoteError):
        note.assert_readable()


@pytest.mark.parametrize(
    "spelling",
    [
        "95_Private./x.md",  # the reported bypass: Win32 strips the dot on creation
        "95_Private. /x.md",  # trailing dot *and* space
        "95_Private /x.md",  # trailing space alone strips the same way
        "10_Notes/note.md.",  # trailing dot on the file segment
        "a./b.md",  # first segment
        "95_Private./nested/deeper.md",  # the bypass at depth
    ],
)
def test_notepath_rejects_segments_with_trailing_dots_or_spaces(
    tmp_path: Path, spelling: str
) -> None:
    """Win32 strips trailing dots and spaces when a name is materialized, so
    while 95_Private does not exist yet, "95_Private./x.md" parses as STANDARD,
    passes the write check, and the eventual mkdir lands the file in the real
    private directory. Such spellings are unaddressable — refuse them."""
    with pytest.raises(VaultPathError):
        NotePath.parse(tmp_path, spelling)


@pytest.mark.parametrize(
    "spelling",
    [
        "40_Persona/Preferences/monthly-review.md",
        "10_Notes/v1.2.notes.md",  # dots inside a segment are ordinary
        "notes/a.b/c.md",
        "10_Notes/my note.md",  # a space *inside* a segment is not stripped
    ],
)
def test_notepath_still_accepts_ordinary_spellings(tmp_path: Path, spelling: str) -> None:
    note = NotePath.parse(tmp_path, spelling)
    assert note.rel == spelling


def test_manifest_safety_rejects_trailing_dot_segments() -> None:
    """The same Win32 hazard applies to crafted manifest entries: the restore
    side door that checks manifest paths must not admit "95_Private./x.md"."""
    assert NotePath.is_manifest_safe("95_Private./planted.md") is False
    assert NotePath.is_manifest_safe("00_Inbox/Web/a.md ") is False
    assert NotePath.is_manifest_safe("98_Archive/Review/a.md") is True


def test_notepath_key_is_case_folded_but_rel_preserves_spelling(tmp_path: Path) -> None:
    note = NotePath.parse(tmp_path, "40_Persona/Model/Profile.md")
    assert note.rel == "40_Persona/Model/Profile.md"
    assert note.key == NotePath.fold("40_Persona/Model/Profile.md")
    assert note.key == note.key.lower()


def test_manifest_path_validation_rejects_the_two_escape_shapes() -> None:
    """path.join(root, absolute) discards root; '..' walks out. Both must be refused."""
    assert NotePath.is_manifest_safe("00_Inbox/Web/a.md") is True
    assert NotePath.is_manifest_safe("98_Archive/Review/a.md") is True
    assert NotePath.is_manifest_safe("/etc/passwd") is False
    assert NotePath.is_manifest_safe("C:/Windows/x.md") is False
    assert NotePath.is_manifest_safe("../../../etc/passwd") is False
    assert NotePath.is_manifest_safe("a/../../b.md") is False
    assert NotePath.is_manifest_safe("") is False
    assert NotePath.is_manifest_safe(None) is False


# ---------- Locking ----------


def test_second_acquirer_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "note.md"
    target.write_text("x", encoding="utf-8")
    first = FileLock(tmp_path / "locks", target).acquire()
    try:
        with pytest.raises(LockConflictError):
            FileLock(tmp_path / "locks", target).acquire()
    finally:
        first.release()


def test_release_does_not_retire_someone_elses_lock(tmp_path: Path) -> None:
    """The production race: a writer whose lock was reaped as stale renamed away
    the next holder's lock in its finally block."""
    target = tmp_path / "note.md"
    target.write_text("x", encoding="utf-8")
    first = FileLock(tmp_path / "locks", target).acquire()
    # Simulate the stale reaper stealing the lock and a new owner taking it.
    first.lock_path.unlink()
    second = FileLock(tmp_path / "locks", target).acquire()
    try:
        first.release()  # must be a no-op now
        assert second.lock_path.exists(), "the current owner's lock was destroyed"
    finally:
        second.release()


def test_stale_lock_is_rotated_not_deleted(tmp_path: Path) -> None:
    target = tmp_path / "note.md"
    target.write_text("x", encoding="utf-8")
    lock = FileLock(tmp_path / "locks", target, stale_after_seconds=0)
    lock.acquire()
    lock.lock_path.unlink()
    stale = FileLock(tmp_path / "locks", target, stale_after_seconds=0)
    stale.lock_path.write_text("{}", encoding="utf-8")
    os.utime(stale.lock_path, (0, 0))
    os.remove(stale.lock_path)
    stale.lock_path.write_text("{}", encoding="utf-8")
    os.utime(stale.lock_path, (0, 0))
    stale.acquire()
    try:
        rotated = list((tmp_path / "locks" / "history").glob("*-stale-*.lock"))
        assert rotated, "a rotated lock must be preserved in history"
    finally:
        stale.release()


# ---------- Audit ----------


def test_audit_chain_detects_tampering(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit.jsonl", agent_label="test")
    log.record("append_note", "a.md", phase="intent")
    log.record("append_note", "a.md", phase="outcome", ok=True)
    ok, _ = log.verify()
    assert ok is True

    lines = (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["note"] = "b.md"
    lines[0] = json.dumps(tampered, ensure_ascii=False, sort_keys=True)
    (tmp_path / "audit.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    ok, bad = AuditLog(tmp_path / "audit.jsonl").verify()
    assert ok is False
    assert bad is not None


def test_audit_records_intent_and_outcome_separately(tmp_path: Path) -> None:
    """A rejected write must be distinguishable from an accepted one."""
    log = AuditLog(tmp_path / "audit.jsonl", agent_label="test")
    log.record("append_note", "a.md", phase="intent")
    log.record("append_note", "a.md", phase="outcome", ok=False, error="HASH_CONFLICT")
    records = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["phase"] for r in records] == ["intent", "outcome"]
    assert records[1]["ok"] is False
    assert records[1]["error"] == "HASH_CONFLICT"


def test_interleaved_writers_keep_the_chain_verifiable(tmp_path: Path) -> None:
    """The deployment shape is one AuditLog per client process over one shared
    log file. Each instance caching the last hash at construction forked the
    chain on the first interleaved append, and every later record — genuine or
    not — failed verify() forever. Appends now serialize on the file and chain
    from the line actually last on disk."""
    log_path = tmp_path / "audit.jsonl"
    first = AuditLog(log_path, agent_label="a")
    second = AuditLog(log_path, agent_label="b")
    for index in range(6):
        writer = first if index % 2 == 0 else second
        writer.record("note_append", f"note-{index}.md", phase="outcome", ok=True)
    ok, bad = AuditLog(log_path).verify()
    assert ok is True, bad
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 6


def test_threaded_records_on_one_instance_keep_the_chain(tmp_path: Path) -> None:
    """Same-process concurrency: the MCP SDK runs handlers on a thread pool, so
    one instance can be recording from several threads at once."""
    log_path = tmp_path / "audit.jsonl"
    log = AuditLog(log_path, agent_label="threads")

    def hammer(thread_index: int) -> None:
        for step in range(5):
            log.record("note_append", f"t{thread_index}-{step}.md", phase="outcome", ok=True)

    threads = [threading.Thread(target=hammer, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    ok, bad = AuditLog(log_path).verify()
    assert ok is True, bad
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 40


def test_chains_from_the_disk_tail_not_the_constructor_snapshot(tmp_path: Path) -> None:
    """A second writer appends after this instance was constructed; the next
    record must chain from the file's actual last line, not the stale value."""
    log_path = tmp_path / "audit.jsonl"
    first = AuditLog(log_path, agent_label="a")
    first.record("note_read", "a.md", phase="outcome", ok=True)
    outsider = AuditLog(log_path, agent_label="b")
    outsider.record("note_read", "b.md", phase="outcome", ok=True)
    first.record("note_read", "c.md", phase="outcome", ok=True)
    ok, bad = AuditLog(log_path).verify()
    assert ok is True, bad


def test_read_last_hash_skips_a_torn_tail(tmp_path: Path) -> None:
    """The backward tail read must conclude what the forward scan concluded:
    the newest *complete* line supplies the hash, and a torn fragment after
    it (an older, unfsynced writer died mid-append) is not part of the chain
    yet."""
    log_path = tmp_path / "audit.jsonl"
    log = AuditLog(log_path, agent_label="torn")
    log.record("note_append", "a.md", phase="outcome", ok=True)
    complete_tail = log_path.read_bytes()
    with log_path.open("ab") as stream:
        stream.write(b'{"at": "torn", "operation": "note_append", "phase": "o')  # no newline

    reopened = AuditLog(log_path)
    expected = json.loads(complete_tail.splitlines()[-1])["hash"]
    assert reopened._read_last_hash() == expected
    # The constructor's snapshot and a fresh read agree; a torn-only log has
    # no complete record and therefore chains from genesis.
    torn_only = tmp_path / "torn-only.jsonl"
    torn_only.write_bytes(b'{"partial": tru')
    assert AuditLog(torn_only)._read_last_hash() == AuditLog.GENESIS


def test_read_last_hash_handles_a_large_log(tmp_path: Path) -> None:
    """The tail read is what keeps record() O(1) as the log grows; a long log
    with blank padding lines must still resolve to the last real record."""
    log_path = tmp_path / "audit.jsonl"
    log = AuditLog(log_path, agent_label="big")
    for index in range(50):
        log.record("note_append", f"n{index}.md", phase="outcome", ok=True)
    with log_path.open("ab") as stream:
        stream.write(b"\n\n" + b" " * 100 + b"\n")  # blanks must be skipped
    reopened = AuditLog(log_path)
    lines = [line for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = json.loads(lines[-1])["hash"]  # the last real record; blanks are skipped
    assert reopened._read_last_hash() == expected


# ---------- audited(): the uniform intent/outcome framing ----------


def test_audited_records_intent_then_successful_outcome(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit.jsonl")
    with audited(log, "note_move", "a.md") as outcome:
        outcome["destination"] = "b.md"
    records = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(r["operation"], r["phase"]) for r in records] == [
        ("note_move", "intent"),
        ("note_move", "outcome"),
    ]
    assert records[1]["ok"] is True
    assert records[1]["destination"] == "b.md"


@pytest.mark.parametrize(
    ("raised", "expected_code"),
    [
        (HashConflict(), "HASH_CONFLICT"),
        (GatewayError("LOCK_BUSY", "busy"), "LOCK_BUSY"),
        (LockConflictError("another agent"), "LOCK_BUSY"),
        (ValueError("surprise"), "INTERNAL"),
    ],
)
def test_audited_records_the_error_code_for_every_rejection(
    tmp_path: Path, raised: Exception, expected_code: str
) -> None:
    log = AuditLog(tmp_path / "audit.jsonl")
    with pytest.raises(type(raised)), audited(log, "note_append", "a.md"):
        raise raised
    records = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert records[0]["phase"] == "intent"
    assert records[1]["phase"] == "outcome"
    assert records[1]["ok"] is False
    assert records[1]["error"] == expected_code


def test_audited_outcome_failure_never_masks_the_original_error(tmp_path: Path) -> None:
    """If the audit write itself fails while the body is already failing, the
    caller must still see the body's error."""
    log = AuditLog(tmp_path / "audit.jsonl")
    calls = {"count": 0}

    original_record = log.record

    def flaky_record(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 2:  # the outcome write
            raise LockConflictError("audit lock wedge")
        return original_record(*args, **kwargs)

    log.record = flaky_record  # type: ignore[method-assign]
    with pytest.raises(HashConflict), audited(log, "note_append", "a.md"):
        raise HashConflict()
    assert calls["count"] == 2


def test_audited_outcome_failure_propagates_on_the_success_path(tmp_path: Path) -> None:
    """The other half of the outcome-failure rule: when the body succeeded, a
    failing outcome write is itself a real failure and must reach the caller.
    The previous `sys.exc_info()[0] is None` probe was evaluated inside the
    handler, where exc_info is never None, so this arm was dead code and the
    success path silently swallowed audit-write failures."""
    log = AuditLog(tmp_path / "audit.jsonl")
    calls = {"count": 0}

    original_record = log.record

    def flaky_record(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 2:  # the outcome write
            raise LockConflictError("audit lock wedge")
        return original_record(*args, **kwargs)

    log.record = flaky_record  # type: ignore[method-assign]
    with pytest.raises(LockConflictError), audited(log, "note_move", "a.md"):
        pass  # the body succeeds; only the outcome write fails
    assert calls["count"] == 2


def _can_symlink() -> bool:
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "t"
        target.mkdir()
        try:
            (Path(folder) / "l").symlink_to(target, target_is_directory=True)
        except (OSError, NotImplementedError):
            return False
        return True


@pytest.mark.skipif(
    not _can_symlink(),
    reason="creating symlinks needs developer mode or admin on Windows",
)
def test_notepath_escape_fallback_triggers_through_a_symlink(tmp_path: Path) -> None:
    """The relative_to fallback ("Path escapes the vault"): a vault-internal
    symlink that resolves outside the root reaches the same containment
    fallback as plain ".." traversal — neither spelling can be judged by
    string guards alone."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x.md").write_text("OUT", encoding="utf-8")
    root = tmp_path / "vault"
    root.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(VaultPathError, match="escapes the vault"):
        NotePath.parse(root, "link/x.md")


@pytest.mark.skipif(
    not _can_symlink(),
    reason="creating symlinks needs developer mode or admin on Windows",
)
def test_notepath_refuses_a_symlink_that_resolves_to_the_vault_root(tmp_path: Path) -> None:
    """The vault-root branch: a symlink pointing at the root itself resolves
    to a zero-segment relative path, which is not a note."""
    root = tmp_path / "vault"
    root.mkdir()
    (root / "self").symlink_to(root, target_is_directory=True)
    with pytest.raises(VaultPathError, match="vault root"):
        NotePath.parse(root, "self")


def test_parse_rejects_traversal_by_the_containment_fallback_without_a_symlink(
    tmp_path: Path,
) -> None:
    """A20, escape arm without a symlink: plain ".." traversal is a containment
    question for resolve()+relative_to, not a Win32 trailing-dot hazard, so it
    must flow past the segment guard into the fallback at policy.py:214-215
    and be refused with the escape message."""
    with pytest.raises(VaultPathError, match="escapes the vault"):
        NotePath.parse(tmp_path, "../outside.md")
    with pytest.raises(VaultPathError, match="escapes the vault"):
        NotePath.parse(tmp_path, "a/../../b.md")


def test_parse_rejects_the_vault_root_without_a_symlink(tmp_path: Path) -> None:
    """A20, vault-root arm without a symlink: "." resolves to the root itself,
    which names no note — the :216-217 branch must refuse it, and the manifest
    gate keeps refusing root spellings now that pure-dot segments pass the
    segment guard."""
    with pytest.raises(VaultPathError, match="vault root"):
        NotePath.parse(tmp_path, ".")
    with pytest.raises(VaultPathError, match="vault root"):
        NotePath.parse(tmp_path, "./")
    assert NotePath.is_manifest_safe(".") is False
    # "./x.md" is vault-relative and non-traversing — the same file as "x.md".
    assert NotePath.is_manifest_safe("./x.md") is True


def test_scope_prefixes_with_an_empty_list_fall_back_to_default_scope() -> None:
    """An explicitly empty prefix list is not an unrestricted ask: the default
    scope decides, so archived history stays out and private is never in."""
    assert scope_prefixes_allows("00_Inbox/a.md", []) is True
    assert scope_prefixes_allows("98_Archive/a.md", []) is False
    assert scope_prefixes_allows("95_Private/a.md", []) is False


def test_from_disk_accepts_a_relative_path(tmp_path: Path) -> None:
    root = tmp_path / "vault"
    (root / "00_Inbox").mkdir(parents=True)
    note = NotePath.from_disk(root, "00_Inbox/a.md")
    assert note.rel == "00_Inbox/a.md"


def test_manifest_safety_rejects_drive_relative_forms() -> None:
    assert NotePath.is_manifest_safe("C:relative") is False
    assert NotePath.is_manifest_safe("D:/absolute.md") is False
