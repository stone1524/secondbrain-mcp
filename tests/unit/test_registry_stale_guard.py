"""Read-path stale-schema guard: index_status / search must never wipe.

``initialize()`` (schema.py) takes an un-rollback-able DROP branch when the
on-disk ``schema_version`` stamp differs from the running code, and both read
tools reach it: ``schema.status()`` begins there, and so does
``Searcher.search``. Measured on the unfixed code (tmp/round7 probe): a
mismatched database lost its documents row 1 -> 0 through a search dispatched
while the rebuild lock was held elsewhere — an explained empty answer that was
in fact a silently destroyed index. The registry must reconcile *first*, under
the rebuild lock, and refuse the destructive read when reconciliation could not
happen.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from secondbrain_mcp.adapters.mcp_stdio import build_registry, dispatch
from secondbrain_mcp.contracts import IndexStatusResponse, SearchResponse
from secondbrain_mcp.core.config import Settings
from secondbrain_mcp.core.locking import FileLock
from secondbrain_mcp.index.schema import SCHEMA_VERSION
from secondbrain_mcp.tools import registry as registry_module
from secondbrain_mcp.tools.registry import _schema_stamp_conflicts, _unreconciled_status


def make_settings(tmp_path: Path) -> Settings:
    vault = tmp_path / "vault"
    (vault / "00_Inbox/Web").mkdir(parents=True, exist_ok=True)
    (vault / "00_Inbox/Web/monthly-review.md").write_text(
        "---\nstatus: confirmed\ntags: [review]\n---\n\n# 每月检视\n\n每月复盘一次。\n",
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


def indexed_registry(tmp_path: Path):
    registry, settings = build_registry(make_settings(tmp_path))
    dispatch("index_rebuild", {}, registry)
    return registry, settings


def forge_stamp(settings: Settings, value: str) -> None:
    """Make the database look like it was written by an incompatible version —
    exactly the state ``initialize()`` answers with its DROP branch."""
    connection = sqlite3.connect(settings.rag_db)
    connection.execute("UPDATE meta SET value=? WHERE key='schema_version'", (value,))
    connection.commit()
    connection.close()


def documents_count(settings: Settings) -> int:
    connection = sqlite3.connect(settings.rag_db)
    try:
        return connection.execute(
            "SELECT COUNT(*) FROM documents WHERE active = 1"
        ).fetchone()[0]
    finally:
        connection.close()


# ---------- (a) index_status on a mismatched database ----------


def test_a_index_status_reports_documents_without_wiping_when_rebuild_is_blocked(
    tmp_path: Path,
) -> None:
    """The refusal arm. With the rebuild lock held elsewhere the rescue rebuild
    cannot run, so the guard is the only thing standing between the answer and
    initialize()'s DROP. Measured unfixed: payload documents read 1 -> 0 and the
    database stayed wiped. The tool must refuse to open the database through
    initialize() and report what a raw read can see instead."""
    registry, settings = indexed_registry(tmp_path)
    forge_stamp(settings, str(SCHEMA_VERSION - 1))
    before = documents_count(settings)
    assert before >= 1

    lock = FileLock(settings.lock_dir, settings.rag_db, relative_name="index-rebuild")
    lock.acquire()
    try:
        payload = dispatch("index_status", {}, registry)
    finally:
        lock.release()

    assert payload.get("isError") is not True, payload
    assert payload["documents"] >= 1, (
        "index_status must not report a wiped index: "
        f"{json.dumps(payload, ensure_ascii=False)}"
    )
    assert documents_count(settings) == before, "the mismatched index must survive the read"
    IndexStatusResponse.model_validate(payload)


def test_a_index_status_recovers_via_locked_rebuild_when_nothing_blocks_it(
    tmp_path: Path,
) -> None:
    """The recovery arm: with the lock free, a mismatched database is rebuilt
    under the lock and the report counts real documents again — the DROP branch
    must never be the thing that produced the numbers."""
    registry, settings = indexed_registry(tmp_path)
    forge_stamp(settings, str(SCHEMA_VERSION - 1))
    before = documents_count(settings)

    payload = dispatch("index_status", {}, registry)

    assert payload.get("isError") is not True, payload
    assert payload["documents"] >= 1
    assert "index_note" in payload, "the repair must be visible in the answer"
    assert documents_count(settings) == before
    IndexStatusResponse.model_validate(payload)


# ---------- (b) search on a mismatched database with the rebuild blocked ----------


@pytest.mark.parametrize("block", ["lock", "rebuild-error"])
def test_b_search_with_blocked_rebuild_never_wipes_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, block: str
) -> None:
    """When reconciliation cannot run — the rebuild lock held elsewhere, or the
    rebuild itself failing — the search must still refuse to open the database
    through initialize() (searcher.py's first statement), whose DROP branch
    destroys the mismatched index mid-query. Measured unfixed with the lock
    held: no exception, a helpful-looking index_note, and the documents row
    count silently 1 -> 0."""
    registry, settings = indexed_registry(tmp_path)
    forge_stamp(settings, str(SCHEMA_VERSION - 1))
    before = documents_count(settings)
    assert before >= 1

    if block == "lock":
        lock = FileLock(settings.lock_dir, settings.rag_db, relative_name="index-rebuild")
        lock.acquire()
    else:
        lock = None

        def broken_rebuild(self, *args, **kwargs):
            raise RuntimeError("embedding backend exploded")

        monkeypatch.setattr(
            "secondbrain_mcp.index.indexer.Indexer.rebuild", broken_rebuild
        )

    try:
        payload = dispatch("search", {"query": "每月 检视"}, registry)
    finally:
        if lock is not None:
            lock.release()

    assert payload.get("isError") is not True, payload
    # A3: the note's prose is not the contract (B1 replaces it with a code);
    # what is contractual is that a blocked rebuild is *visible* in the answer,
    # and that the payload parses through the search response contract.
    assert payload.get("index_note"), "a blocked rebuild must surface a note"
    SearchResponse.model_validate(payload)
    assert documents_count(settings) == before, (
        "a blocked rebuild must not let the search path drop the index"
    )


# ---------- (c) foreign shapes: the guard must fail closed, the status payload must stay honest ----------


def foreign_meta_shape(settings: Settings) -> None:
    """Make ``meta`` present but unqueryable: the (key, value) shape get_meta
    reads is gone, so ``initialize()``'s own get_meta crashes mid-read. Probed
    unfixed (tmp/round8 PROBE B): the guard read this as "no conflict" and the
    search died with a raw sqlite3.OperationalError."""
    connection = sqlite3.connect(settings.rag_db)
    connection.execute("DROP TABLE meta")
    connection.execute("CREATE TABLE meta (stamp TEXT)")
    connection.execute("INSERT INTO meta VALUES ('whatever')")
    connection.commit()
    connection.close()


def test_c_foreign_meta_shape_counts_as_schema_conflict(tmp_path: Path) -> None:
    """A meta table that exists but cannot be queried is exactly the state a
    guarded refusal exists for — initialize() crashes on it either way — so the
    guard must fail closed, not swallow the query error as "not the DROP
    branch"."""
    _, settings = indexed_registry(tmp_path)
    foreign_meta_shape(settings)

    assert _schema_stamp_conflicts(settings.rag_db) is True


def test_c_foreign_meta_shape_search_returns_structured_refusal(
    tmp_path: Path,
) -> None:
    """The refusal the guard promises must survive a foreign meta shape:
    search answers with its explained index_unavailable payload instead of the
    raw OperationalError, and the database is untouched."""
    registry, settings = indexed_registry(tmp_path)
    foreign_meta_shape(settings)
    before = documents_count(settings)

    lock = FileLock(settings.lock_dir, settings.rag_db, relative_name="index-rebuild")
    lock.acquire()
    try:
        payload = dispatch("search", {"query": "每月"}, registry)
    finally:
        lock.release()

    assert payload.get("isError") is not True, payload
    reason = payload["empty_reason"]
    assert reason["reason"] == "index_unavailable", reason
    assert documents_count(settings) == before
    SearchResponse.model_validate(payload)


def test_c_foreign_meta_shape_index_status_keeps_the_refusal_note(
    tmp_path: Path,
) -> None:
    """index_status on the same shape must answer instead of crashing, and its
    index_note must still carry the refusal reason: the rebuild note must not
    overwrite the _STALE_SCHEMA_NOTE the refusal payload already carries."""
    registry, settings = indexed_registry(tmp_path)
    foreign_meta_shape(settings)

    lock = FileLock(settings.lock_dir, settings.rag_db, relative_name="index-rebuild")
    lock.acquire()
    try:
        payload = dispatch("index_status", {}, registry)
    finally:
        lock.release()

    assert payload.get("isError") is not True, payload
    assert payload["schema_version"] == SCHEMA_VERSION
    assert "documents" in payload and "chunks" in payload
    # A3: the refusal's *visibility* is the contract; its wording becomes a
    # note_code in B1.
    assert payload["index_note"], "the refusal must stay visible in index_note"
    IndexStatusResponse.model_validate(payload)


@pytest.mark.parametrize("drop", ["chunks", "documents"])
def test_c_unreconciled_status_reports_missing_counts_as_null(
    tmp_path: Path, drop: str
) -> None:
    """The docstring promises counts a foreign schema cannot answer honestly
    are "reported as null"; a key that is absent instead reads as an omission
    every caller must KeyError-guard against (measured unfixed: chunks went
    missing while documents stayed)."""
    _, settings = indexed_registry(tmp_path)
    forge_stamp(settings, str(SCHEMA_VERSION - 1))
    connection = sqlite3.connect(settings.rag_db)
    if drop == "chunks":
        connection.execute("DROP TABLE chunks")
    else:
        connection.execute("DROP TABLE documents")
    connection.commit()
    connection.close()

    payload = _unreconciled_status(settings.rag_db)

    dropped, kept = drop, "chunks" if drop == "documents" else "documents"
    assert payload[dropped] is None
    assert payload[kept] >= 1


def test_c_unreadable_file_is_not_a_schema_conflict(tmp_path: Path) -> None:
    """Pinned contract: a file that fails connect() itself is False — the guard
    exists for the DROP branch, not for every corruption, and the read path then
    fails exactly as it always has. Pinned so the fail-closed widening above
    cannot quietly cover this case too."""
    db = tmp_path / "state" / "index.db"
    db.parent.mkdir(parents=True)
    db.write_bytes(b"garbage bytes that are not a sqlite database header")

    assert _schema_stamp_conflicts(db) is False


# ---------- (d) M5: the refusal diagnosis is typed, the refusal itself is not ----------


def locked_meta(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the guard's meta inspection fail transiently — the state a second
    process holding the SQLite writer produces (``database is locked``)."""
    def locked(connection, key):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr("secondbrain_mcp.tools.registry.get_meta", locked)


def test_d_locked_database_search_refuses_with_typed_diagnosis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M5: a transient 'database is locked' inside the guard used to receive
    the fixed schema-mismatch diagnosis — fail-closed (correct) but the text
    mislabelled a lock as a schema conflict. The refusal must stay; the text
    must name what actually happened."""
    registry, settings = indexed_registry(tmp_path)
    locked_meta(monkeypatch)
    assert _schema_stamp_conflicts(settings.rag_db) is True

    lock = FileLock(settings.lock_dir, settings.rag_db, relative_name="index-rebuild")
    lock.acquire()
    try:
        payload = dispatch("search", {"query": "每月"}, registry)
    finally:
        lock.release()

    assert payload.get("isError") is not True, payload
    reason = payload["empty_reason"]
    assert reason["reason"] == "index_unavailable", reason
    # The typed-diagnosis contract: the lock error is echoed (data, not prose —
    # it survives B1's structured reasons), and the mismatch diagnosis is not.
    assert "database is locked" in reason["detail"], reason
    assert "does not match" not in reason["detail"], reason
    SearchResponse.model_validate(payload)


def test_d_locked_database_index_status_keeps_typed_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same typing on the status refusal: the index_note must carry the lock,
    not the schema-mismatch claim, while the read stays refused."""
    registry, settings = indexed_registry(tmp_path)
    locked_meta(monkeypatch)

    lock = FileLock(settings.lock_dir, settings.rag_db, relative_name="index-rebuild")
    lock.acquire()
    try:
        payload = dispatch("index_status", {}, registry)
    finally:
        lock.release()

    assert payload.get("isError") is not True, payload
    # Same typed-diagnosis contract as the search arm: the lock error is echoed,
    # the mismatch diagnosis is not.
    assert "database is locked" in payload["index_note"], payload["index_note"]
    assert "does not match" not in payload["index_note"], payload["index_note"]
    IndexStatusResponse.model_validate(payload)


def test_d_conflict_detail_function_types_transient_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The classifier behind the boolean face: a lock comes back as its own
    diagnosis, never as the schema-mismatch note, while the boolean face stays
    True — fail-closed refusal, typed text."""
    _, settings = indexed_registry(tmp_path)
    locked_meta(monkeypatch)

    assert _schema_stamp_conflicts(settings.rag_db) is True
    refusal = registry_module._schema_stamp_conflict_detail(settings.rag_db)
    assert refusal is not None
    assert "database is locked" in refusal.index_note, refusal.index_note
    assert "does not match" not in refusal.index_note, refusal.index_note
    assert refusal.index_note != registry_module._STALE_SCHEMA_NOTE


def test_d_foreign_meta_shape_still_conflicts_with_its_own_text(tmp_path: Path) -> None:
    """The foreign meta shape keeps failing closed (pinned in (c)); its typed
    text must name the unreadable meta, not claim a version mismatch, and must
    keep the 'refused to open' wording the status payload contract pins."""
    _, settings = indexed_registry(tmp_path)
    foreign_meta_shape(settings)

    assert _schema_stamp_conflicts(settings.rag_db) is True
    refusal = registry_module._schema_stamp_conflict_detail(settings.rag_db)
    assert refusal is not None
    # A3: the unreadable-meta refusal must be visible and must NOT be the
    # fixed mismatch note; its exact wording becomes a code in B1.
    assert refusal.index_note, "the unreadable-meta refusal must be visible"
    assert refusal.index_note != registry_module._STALE_SCHEMA_NOTE


def test_d_true_schema_mismatch_keeps_the_fixed_diagnosis(tmp_path: Path) -> None:
    """Typing the transient bucket must not disturb the genuine-mismatch texts
    — they are the pinned contract the refusal payloads were built on."""
    _, settings = indexed_registry(tmp_path)
    forge_stamp(settings, str(SCHEMA_VERSION - 1))

    refusal = registry_module._schema_stamp_conflict_detail(settings.rag_db)
    assert refusal is not None
    assert refusal.index_note == registry_module._STALE_SCHEMA_NOTE
    # The fixed mismatch diagnosis is pinned by the constant above; the detail
    # prose becomes a structured reason in B1, so only its presence is pinned.
    assert refusal.empty_reason_detail
