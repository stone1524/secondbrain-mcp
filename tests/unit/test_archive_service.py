"""ArchiveService-level tests: batch listing, request validation, and the
in-lock race re-checks.

The race branches (content changed under the lock, destination created under
the lock, original path re-occupied under the lock) sit between the plan-time
check and the move, all inside one call — no thread scheduling can hit that
window reliably. ``ArchiveService.before_move`` is the deterministic seam: the
hook runs inside the path lock, exactly where a concurrent writer would land,
so each race is played rather than hoped for.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from secondbrain_mcp.core.audit import AuditLog
from secondbrain_mcp.core.errors import GatewayError, InvalidArguments
from secondbrain_mcp.core.locking import FileLock
from secondbrain_mcp.services.archive import ArchiveService


def make_service(tmp_path: Path, **overrides) -> ArchiveService:
    vault = tmp_path / "vault"
    for sub in ("00_Inbox", "98_Archive"):
        (vault / sub).mkdir(parents=True, exist_ok=True)
    kwargs = {
        "root": vault,
        "audit": AuditLog(tmp_path / "state" / "audit.jsonl"),
        "lock_dir": tmp_path / "state" / "locks",
    }
    kwargs.update(overrides)
    return ArchiveService(**kwargs)


def seed_note(vault: Path, rel: str, text: str = "# note\n") -> str:
    path = vault / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive_one(service: ArchiveService, rel: str) -> dict:
    """Seed, then archive a single note for real; returns the archive result."""
    digest = seed_note(service.root, rel)
    return service.archive([{"note": rel, "hash": digest}], dry_run=False)


# ---------- list_batches: the discovery path for restore ----------


def test_list_batches_is_empty_before_any_archive(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    assert service.list_batches() == []


def test_list_batches_reports_each_batch_state_and_counts(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    done = archive_one(service, "00_Inbox/a.md")
    assert done["archived"] == 1

    batches = service.list_batches()
    assert len(batches) == 1
    assert batches[0]["batch_id"] == done["manifest"]
    assert batches[0]["state"] == "complete"
    assert batches[0]["entries"] == 1
    assert batches[0]["restored"] == 0

    restored = service.restore(done["manifest"], dry_run=False)
    assert restored["restored"] == 1
    assert service.list_batches()[0]["restored"] == 1


def test_list_batches_reports_unreadable_manifests_as_placeholders(tmp_path: Path) -> None:
    """A35 (discovery side): an unparseable manifest is exactly the batch that
    restore will refuse, so list_batches must surface it as an "unreadable"
    placeholder instead of hiding it between the silent skips."""
    service = make_service(tmp_path)
    manifests = service.manifest_root
    manifests.mkdir(parents=True)
    (manifests / "batch-broken.json").write_text("{not json", encoding="utf-8")
    listed = service.list_batches()
    assert len(listed) == 1
    assert listed[0]["batch_id"] == "batch-broken"
    assert listed[0]["state"] == "unreadable"
    assert listed[0]["entries"] == 0


def test_list_batches_is_newest_first_and_honours_the_limit(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    manifests = service.manifest_root
    manifests.mkdir(parents=True)
    for index in (1, 2, 3):
        (manifests / f"batch-2026010100000{index}-x.json").write_text(
            json.dumps(
                {
                    "at": f"2026-01-01T00:00:0{index}",
                    "state": "complete",
                    "entries": [],
                    "restores": [],
                }
            ),
            encoding="utf-8",
        )
    listed = service.list_batches(limit=2)
    # No batch_id field: the file stem is the identifier.
    assert [batch["batch_id"] for batch in listed] == [
        "batch-20260101000003-x",
        "batch-20260101000002-x",
    ]


def test_list_batches_reports_wrong_typed_manifest_fields_as_placeholders(
    tmp_path: Path,
) -> None:
    """A manifest that parses but carries wrong-typed fields (at=5) used to
    escape to the registry's ArchiveBatchItem validation as an opaque tool
    error, taking the whole listing down — the field-level sibling of the
    unreadable guard, same A35 rule."""
    service = make_service(tmp_path)
    done = archive_one(service, "00_Inbox/a.md")
    manifest_path = service.manifest_root / f"{done['manifest']}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["at"] = 5
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    listed = service.list_batches()

    assert listed[0]["state"] == "malformed", listed
    assert listed[0]["batch_id"] == done["manifest"], listed
    assert listed[0]["error"], listed


def test_restore_reports_completion_despite_a_wrong_typed_batch_id(
    tmp_path: Path,
) -> None:
    """batch_id is echoed metadata: a wrong-typed id in the manifest used to
    raise the response contract's ValidationError after every os.replace had
    already landed, telling the caller a finished restore failed. The
    response must report the restore as completed, id stringified."""
    service = make_service(tmp_path)
    done = archive_one(service, "00_Inbox/a.md")
    manifest_path = service.manifest_root / f"{done['manifest']}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["batch_id"] = 12345
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    restored = service.restore(done["manifest"], dry_run=False)

    assert restored["restored"] == 1, restored
    assert restored["batch_id"] == "12345", restored
    assert (service.root / "00_Inbox/a.md").exists()
    assert not (service.root / "98_Archive/00_Inbox/a.md").exists()


# ---------- restore on a corrupt manifest (A35) ----------


def test_restore_refuses_a_corrupt_manifest_as_invalid_arguments(tmp_path: Path) -> None:
    """A truncated manifest used to escape restore() as a bare
    json.JSONDecodeError; it must come out as an InvalidArguments naming the
    bad manifest file, with recovery advice — for "latest" and the explicit
    batch_id alike."""
    service = make_service(tmp_path)
    manifests = service.manifest_root
    manifests.mkdir(parents=True)
    (manifests / "batch-broken.json").write_text(
        '{"schema_version": 1, "entries": [ TRUNCATED', encoding="utf-8"
    )

    for batch_id in ("latest", "batch-broken"):
        with pytest.raises(InvalidArguments, match=r"batch-broken\.json"):
            service.restore(batch_id, dry_run=True)

    with pytest.raises(GatewayError) as excinfo:
        service.restore("batch-broken", dry_run=True)
    assert excinfo.value.code == "INVALID_ARGUMENTS"
    assert "batch-broken.json" in excinfo.value.message
    assert excinfo.value.recovery


# ---------- in-lock race re-checks (before_move seam) ----------


def test_move_skips_when_content_changes_under_the_lock(tmp_path: Path) -> None:
    """A writer that rewrites the note between the plan and the in-lock
    re-verification must not see its content silently archived."""
    service = make_service(tmp_path)

    def concurrent_writer(rel: str) -> None:
        (service.root / rel).write_text("# changed by a concurrent writer\n", encoding="utf-8")

    service.before_move = concurrent_writer
    result = archive_one(service, "00_Inbox/a.md")
    assert result["archived"] == 0
    assert result["results"][0]["status"] == "skipped"
    assert "content changed" in result["results"][0]["reason"]
    assert (service.root / "00_Inbox/a.md").exists()


def test_move_skips_when_the_destination_appears_under_the_lock(tmp_path: Path) -> None:
    """os.replace would silently clobber a destination created between the
    plan-time check and the move; the under-lock re-check refuses instead."""
    service = make_service(tmp_path)
    destination = service.root / "98_Archive/Review/manual/a.md"

    def concurrent_creator(rel: str) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("created in the race window\n", encoding="utf-8")

    service.before_move = concurrent_creator
    result = archive_one(service, "00_Inbox/a.md")
    assert result["archived"] == 0
    assert result["results"][0]["status"] == "skipped"
    assert "destination already exists" in result["results"][0]["reason"]
    assert (service.root / "00_Inbox/a.md").exists()
    assert destination.read_text(encoding="utf-8") == "created in the race window\n"


def test_lock_contention_during_the_move_is_a_skip(tmp_path: Path) -> None:
    """The move already holds the note's lock; a second acquirer is the
    deterministic stand-in for a contending writer, and must surface as a
    skip, not an unhandled LockConflictError."""
    service = make_service(tmp_path)

    def contend(rel: str) -> None:
        # Raises LockConflictError (the lock file exists, O_CREAT|O_EXCL);
        # the error must escape the hook so the entry-loop except sees it.
        FileLock(service.lock_dir, service.root / rel, relative_name=rel).acquire()

    service.before_move = contend
    result = archive_one(service, "00_Inbox/a.md")
    assert result["archived"] == 0
    assert result["results"][0]["status"] == "skipped"


def test_oserror_during_the_move_is_a_skip(tmp_path: Path) -> None:
    service = make_service(tmp_path)

    def explode(rel: str) -> None:
        raise OSError("simulated disk failure")

    service.before_move = explode
    result = archive_one(service, "00_Inbox/a.md")
    assert result["archived"] == 0
    assert result["results"][0] == {
        "note": "00_Inbox/a.md",
        "status": "skipped",
        "reason": "simulated disk failure",
    }


def test_move_records_the_entry_when_destination_stat_fails_after_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A37: os.replace succeeded but destination.stat() failed — the file IS at
    its destination, so the entry must reach the manifest (size None) and the
    result must say archived. Writing an empty manifest here stranded a moved
    file with no rollback record. The manifest produced in this window must
    then actually roll the file back."""
    service = make_service(tmp_path)
    digest = seed_note(service.root, "00_Inbox/Web/note.md")
    destination = service.root / "98_Archive/Review/manual/note.md"

    original_stat = Path.stat

    def failing_stat(self, *args, **kwargs):
        if Path(self) == destination:
            # errno 2 (ENOENT) like the repro: pre-move exists() checks fold
            # this into "not there yet", the post-move stat() call does not.
            raise OSError(2, "repro: stat failed right after os.replace")
        return original_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", failing_stat)
    result = service.archive([{"note": "00_Inbox/Web/note.md", "hash": digest}], dry_run=False)
    monkeypatch.undo()

    assert result["archived"] == 1
    assert result["results"][0]["status"] == "archived"
    assert destination.exists()

    manifest = json.loads(
        (service.manifest_root / f"{result['manifest']}.json").read_text(encoding="utf-8")
    )
    assert manifest["state"] == "complete"
    assert len(manifest["entries"]) == 1
    assert manifest["entries"][0]["from"] == "00_Inbox/Web/note.md"
    assert manifest["entries"][0]["size"] is None

    # The manifest matches what is on disk: restore rolls the file back.
    restored = service.restore(result["manifest"], dry_run=False)
    assert restored["restored"] == 1
    assert (service.root / "00_Inbox/Web/note.md").exists()
    assert not destination.exists()


def test_restore_skips_when_the_original_reappears_under_the_lock(tmp_path: Path) -> None:
    """A writer that recreates the original path between the occupied-check
    and the replace must not be clobbered by the restore."""
    service = make_service(tmp_path)
    archive_one(service, "00_Inbox/a.md")

    def squat(rel: str) -> None:
        (service.root / rel).parent.mkdir(parents=True, exist_ok=True)
        (service.root / rel).write_text("# recreated by a concurrent writer\n", encoding="utf-8")

    service.before_move = squat
    result = service.restore("latest", dry_run=False)
    assert result["restored"] == 0
    assert result["results"][0]["status"] == "skipped"
    assert "occupied" in result["results"][0]["reason"]
    assert (service.root / "00_Inbox/a.md").read_text(encoding="utf-8") == (
        "# recreated by a concurrent writer\n"
    )


def test_restore_reports_oserror_as_a_skip(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    archive_one(service, "00_Inbox/a.md")

    def explode(rel: str) -> None:
        raise OSError("simulated disk failure")

    service.before_move = explode
    result = service.restore("latest", dry_run=False)
    assert result["restored"] == 0
    assert result["results"][0] == {
        "note": "00_Inbox/a.md",
        "status": "skipped",
        "reason": "simulated disk failure",
    }


# ---------- request validation and destination planning ----------


def test_archive_refuses_an_empty_request_list(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    with pytest.raises(InvalidArguments, match=r"notes\[\] is required"):
        service.archive([])


def test_archive_rejects_a_note_already_inside_the_archive_area(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    digest = seed_note(service.root, "98_Archive/Review/manual/a.md")
    result = service.archive(
        [{"note": "98_Archive/Review/manual/a.md", "hash": digest}], dry_run=False
    )
    assert result["results"][0]["status"] == "rejected"
    assert "already inside the archive" in result["results"][0]["reason"]


def test_archive_rejects_escape_and_missing_paths(tmp_path: Path) -> None:
    """Traversal spellings are PathDenied rejections; absent notes are
    NoteNotFound rejections — both per-note, neither aborts the batch."""
    service = make_service(tmp_path)
    result = service.archive(
        [
            {"note": "../outside.md", "hash": "x"},
            {"note": "00_Inbox/missing.md", "hash": "x"},
        ],
        dry_run=False,
    )
    by_note = {item["note"]: item for item in result["results"]}
    assert by_note["../outside.md"]["status"] == "rejected"
    assert by_note["00_Inbox/missing.md"]["status"] == "rejected"
    assert result["archived"] == 0


def test_archive_suffixes_the_destination_on_a_name_collision(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    plain = service.root / "98_Archive/Review/manual/a.md"
    plain.parent.mkdir(parents=True, exist_ok=True)
    plain.write_text("taken", encoding="utf-8")

    result = archive_one(service, "00_Inbox/a.md")
    assert result["archived"] == 1
    destination = result["results"][0]["destination"]
    assert destination.startswith("98_Archive/Review/manual/a-")
    assert (service.root / destination).exists()


def test_archive_skips_when_even_the_hash_suffixed_destination_exists(tmp_path: Path) -> None:
    """_destination retries exactly once with a digest suffix; when that name
    is also taken, the move-loop existence check refuses to overwrite it."""
    service = make_service(tmp_path)
    source = service.root / "00_Inbox/a.md"
    digest = seed_note(service.root, "00_Inbox/a.md")
    category_dir = service.root / "98_Archive/Review/manual"
    category_dir.mkdir(parents=True, exist_ok=True)
    (category_dir / "a.md").write_text("taken", encoding="utf-8")
    # the exact suffixed name _destination will produce:
    suffix = hashlib.sha256(source.read_bytes()).hexdigest()[:10]
    (category_dir / f"a-{suffix}.md").write_text("taken", encoding="utf-8")

    result = service.archive([{"note": "00_Inbox/a.md", "hash": digest}], dry_run=False)
    assert result["archived"] == 0
    assert result["results"][0]["status"] == "skipped"
    assert "destination already exists" in result["results"][0]["reason"]


def test_service_without_a_lock_dir_still_reverifies_before_moving(tmp_path: Path) -> None:
    """The null lock drops only the cross-process mutex; the in-lock
    re-verification must still run — and still catch a racing writer."""
    service = make_service(tmp_path, lock_dir=None)

    result = archive_one(service, "00_Inbox/a.md")
    assert result["archived"] == 1

    digest = seed_note(service.root, "00_Inbox/b.md")

    def concurrent_writer(rel: str) -> None:
        (service.root / rel).write_text("# changed by a concurrent writer\n", encoding="utf-8")

    service.before_move = concurrent_writer
    raced = service.archive([{"note": "00_Inbox/b.md", "hash": digest}], dry_run=False)
    assert raced["archived"] == 0
    assert raced["results"][0]["status"] == "skipped"
    assert "content changed" in raced["results"][0]["reason"]
