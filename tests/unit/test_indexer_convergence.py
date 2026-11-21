"""Incremental-index convergence tests.

Two production defects encoded here, probed first in tmp/round8/probe_indexer_b9_b11.py:

* An empty note produces zero chunks by design (``chunk_note("") == []``), which
  the completeness check read as "work not done" — so every incremental run
  re-indexed the note and the run never converged.
* A Windows case-only rename (GARDEN.md -> garden.md) left the old documents
  row active: ``Path.exists()`` matches any casing on NTFS, the new spelling
  was written as a second active row, and df doubled for every term the note
  carries.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from secondbrain_mcp.index.indexer import index_vault
from secondbrain_mcp.index.searcher import Query, Searcher


def _document_rows(db: Path) -> list[tuple[str, int]]:
    connection = sqlite3.connect(db)
    try:
        return connection.execute(
            "SELECT path, active FROM documents ORDER BY path"
        ).fetchall()
    finally:
        connection.close()


def test_empty_note_converges_after_first_index(tmp_path: Path) -> None:
    """A 0-byte note is fully indexed the first time (it has no chunks by
    design); every later incremental run must count it as unchanged instead of
    re-processing it forever."""
    vault = tmp_path / "vault"
    (vault / "00_Inbox/Web").mkdir(parents=True)
    (vault / "00_Inbox/Web/empty.md").write_bytes(b"")
    (vault / "00_Inbox/Web/normal.md").write_text(
        "# 正常笔记\n\n有一些内容，足够分词。\n", encoding="utf-8"
    )
    db = tmp_path / "index.db"

    first = index_vault(vault, db)
    assert first.indexed == 2

    for _ in range(2):
        report = index_vault(vault, db)
        assert report.indexed == 0, "the empty note must not be re-processed"
        assert report.unchanged == 2
        assert report.chunks == 0

    connection = sqlite3.connect(db)
    connection.row_factory = sqlite3.Row
    try:
        row = connection.execute(
            "SELECT active, embed_state FROM documents WHERE path = ?",
            ("00_Inbox/Web/empty.md",),
        ).fetchone()
        chunk_count = connection.execute(
            "SELECT COUNT(*) AS n FROM chunks WHERE path = ? AND active = 1",
            ("00_Inbox/Web/empty.md",),
        ).fetchone()["n"]
    finally:
        connection.close()
    assert row is not None and row["active"] == 1
    assert row["embed_state"] == "EMPTY"
    assert chunk_count == 0


def test_blank_but_nonempty_note_converges(tmp_path: Path) -> None:
    """Same defect family: any note whose every line is blank yields zero
    chunks. The convergence fix must cover it, not just the 0-byte case."""
    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    (vault / "10_Notes/blank.md").write_text(" \n\n\t\n", encoding="utf-8")
    db = tmp_path / "index.db"

    assert index_vault(vault, db).indexed == 1
    again = index_vault(vault, db)
    assert again.indexed == 0
    assert again.unchanged == 1


def test_case_only_rename_leaves_one_active_row(tmp_path: Path) -> None:
    """A case-only rename on Windows must retire the old spelling: two active
    rows for one file double df and distort ranking."""
    vault = tmp_path / "vault"
    (vault / "00_Inbox/Web").mkdir(parents=True)
    note = vault / "00_Inbox/Web/GARDEN.md"
    note.write_text("# Garden\n\nWatering schedule for the garden.\n", encoding="utf-8")
    db = tmp_path / "index.db"
    index_vault(vault, db)

    note.rename(note.with_name("garden.md"))
    report = index_vault(vault, db)
    assert report.deactivated >= 1

    rows = _document_rows(db)
    assert ("00_Inbox/Web/GARDEN.md", 0) in rows, "old spelling must be retired"
    active = [path for path, is_active in rows if is_active == 1]
    assert active == ["00_Inbox/Web/garden.md"]

    hits, _ = Searcher(db).search(Query(text="garden", mode="lexical"))
    notes = [hit.note for hit in hits]
    assert "00_Inbox/Web/GARDEN.md" not in notes
    assert notes.count("00_Inbox/Web/garden.md") == 1, "df must not double"

    # and the next run is stable: the new spelling is complete, nothing is
    # re-indexed and nothing is re-deactivated
    again = index_vault(vault, db)
    assert again.indexed == 0
    assert again.deactivated == 0


def test_default_run_after_an_archive_run_walks_the_vault_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-8 M3: an include_archive=True run writes lexical rows for archive
    files. The next default run does not visit archive spellings, so
    _deactivate_vanished saw "active rows not in visited" and paid a second
    full-vault walk to re-check a scope this run had chosen not to index —
    every default increment carried that walk forever. Skipped-but-present
    files count as visited instead, so one walk per increment remains."""
    import secondbrain_mcp.index.indexer as indexer_module

    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    (vault / "98_Archive/Review").mkdir(parents=True)
    (vault / "10_Notes/real.md").write_text(
        "# Real\n\n增量索引的收敛验证内容。\n", encoding="utf-8"
    )
    (vault / "98_Archive/Review/old.md").write_text(
        "# Old\n\n归档区历史内容。\n", encoding="utf-8"
    )
    db = tmp_path / "index.db"

    archive_run = index_vault(vault, db, include_archive=True)
    assert archive_run.indexed == 2, "standard note + archive note (lexical only)"

    walk_calls = {"count": 0}
    original_walk = indexer_module._walk

    def counting_walk(root: Path) -> list[Path]:
        walk_calls["count"] += 1
        return original_walk(root)

    monkeypatch.setattr(indexer_module, "_walk", counting_walk)
    report = index_vault(vault, db)
    monkeypatch.undo()

    assert report.indexed == 0
    assert report.deactivated == 0, "a present archive row is not vanished work"
    assert walk_calls["count"] == 1, (
        "only the scan's own walk; the deactivate phase must not pay a second "
        f"full-vault walk (read {walk_calls['count']})"
    )
    rows = dict(_document_rows(db))
    assert rows["98_Archive/Review/old.md"] == 1, "the archive row stays active"


def test_default_run_still_retires_a_deleted_archive_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The M3 fix must not overreach: a genuinely vanished archive file is
    still retired by the default run — which needs the deactivate phase's
    presence walk, so the walk counter legitimately reads two here."""
    import secondbrain_mcp.index.indexer as indexer_module

    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    (vault / "98_Archive/Review").mkdir(parents=True)
    (vault / "10_Notes/real.md").write_text(
        "# Real\n\n增量索引的收敛验证内容。\n", encoding="utf-8"
    )
    (vault / "98_Archive/Review/old.md").write_text(
        "# Old\n\n归档区历史内容。\n", encoding="utf-8"
    )
    db = tmp_path / "index.db"
    index_vault(vault, db, include_archive=True)
    (vault / "98_Archive/Review/old.md").unlink()

    walk_calls = {"count": 0}
    original_walk = indexer_module._walk

    def counting_walk(root: Path) -> list[Path]:
        walk_calls["count"] += 1
        return original_walk(root)

    monkeypatch.setattr(indexer_module, "_walk", counting_walk)
    report = index_vault(vault, db)
    monkeypatch.undo()

    assert report.deactivated == 1
    assert walk_calls["count"] == 2, "scan walk + the deactivate presence walk"
    rows = dict(_document_rows(db))
    assert rows["98_Archive/Review/old.md"] == 0, "the vanished row is retired"


def test_empty_stamp_completeness_agrees_with_the_chunk_count(tmp_path: Path) -> None:
    """Round-8 M4: _is_complete early-returned True on embed_state='EMPTY'
    without counting chunks, so a hand-edited row carrying EMPTY next to live
    chunks was permanent. The stamp is only trusted when the count agrees:
    EMPTY with zero chunks is complete, EMPTY with live chunks is not."""
    from secondbrain_mcp.core.policy import IndexDecision
    from secondbrain_mcp.index.indexer import Indexer
    from secondbrain_mcp.index.schema import initialize

    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    (vault / "10_Notes/real.md").write_text(
        "# Real\n\n一些足够分词的内容。\n", encoding="utf-8"
    )
    db = tmp_path / "index.db"
    index_vault(vault, db)

    connection = initialize(db)
    try:
        # Bare INSERT: a row no _write_one pass could have produced — EMPTY
        # stamp, no chunk rows, a hash that matches nothing on disk.
        connection.execute(
            "INSERT INTO documents(path, content_hash, size, mtime, updated_at,"
            " embed_state, active) VALUES(?, ?, ?, ?, ?, ?, 1)",
            (
                "10_Notes/ghost.md",
                "deadbeef",
                0,
                0.0,
                "1970-01-01T00:00:00+00:00",
                "EMPTY",
            ),
        )
        indexer = Indexer(vault, db)
        complete = indexer._is_complete(
            connection, "10_Notes/ghost.md", "deadbeef", IndexDecision.INDEX
        )
        assert complete is True, "EMPTY with zero chunks is complete"

        for ordinal in (0, 1):
            connection.execute(
                "INSERT INTO chunks(id, path, heading, title, ordinal, content,"
                " token_count, body_chars, active) VALUES(?, ?, ?, ?, ?, ?, ?, ?, 1)",
                (
                    f"c{ordinal}",
                    "10_Notes/ghost.md",
                    "",
                    "",
                    ordinal,
                    "x" if ordinal == 0 else "y",
                    1,
                    1,
                ),
            )
        healed = indexer._is_complete(
            connection, "10_Notes/ghost.md", "deadbeef", IndexDecision.INDEX
        )
        assert healed is False, "EMPTY next to live chunks must re-process"
    finally:
        connection.close()


def test_warm_scan_report_shape_is_unchanged_by_the_snapshot_scan(
    tmp_path: Path,
) -> None:
    """The completeness preload is a read-path change only: an all-unchanged
    warm scan must still converge to the same four counters — indexed 0,
    skipped 0, vanished 0, unchanged = every indexed note — with private and
    archive files present to keep the skip counting honest. The 10k-tier shape
    ({indexed: 0, unchanged: 10000, skipped: 0, vanished: 0}) is pinned by the
    tmp/round9 probe run."""
    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    (vault / "95_Private").mkdir()
    (vault / "98_Archive").mkdir()
    (vault / "10_Notes/one.md").write_text("# One\n\n第一篇。\n", encoding="utf-8")
    (vault / "10_Notes/two.md").write_text("# Two\n\n第二篇。\n", encoding="utf-8")
    (vault / "10_Notes/empty.md").write_bytes(b"")
    (vault / "95_Private/secret.md").write_text("# s\n\nPRIVATE\n", encoding="utf-8")
    (vault / "98_Archive/old.md").write_text("# Old\n\n归档内容。\n", encoding="utf-8")
    db = tmp_path / "index.db"

    first = index_vault(vault, db)
    assert first.indexed == 3
    assert first.skipped == 2

    second = index_vault(vault, db)
    assert (second.indexed, second.unchanged, second.skipped, second.vanished) == (
        0,
        3,
        2,
        0,
    )


def test_warm_scan_skips_file_reads_when_size_and_mtime_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When size and mtime match the stored documents row and the document is
    complete, _scan must short-circuit without reading file bytes or hashing."""
    vault = tmp_path / "vault"
    (vault / "10_Notes").mkdir(parents=True)
    one = vault / "10_Notes/one.md"
    two = vault / "10_Notes/two.md"
    one.write_text("# One\n\n第一篇内容。\n", encoding="utf-8")
    two.write_text("# Two\n\n第二篇内容。\n", encoding="utf-8")
    db = tmp_path / "index.db"

    first = index_vault(vault, db)
    assert first.indexed == 2

    reads: list[str] = []
    real_read_bytes = Path.read_bytes

    def counting_read_bytes(self: Path) -> bytes:
        reads.append(self.name)
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", counting_read_bytes)
    warm = index_vault(vault, db)
    assert warm.indexed == 0
    assert warm.unchanged == 2
    assert reads == [], f"warm scan must not read unchanged files, read: {reads}"

    # Mutate one file: only the mutated file may be read on the next incremental run.
    two.write_text("# Two\n\n第二篇内容已更新，长度变化。\n", encoding="utf-8")
    reads.clear()
    incremental = index_vault(vault, db)
    assert incremental.indexed == 1
    assert incremental.unchanged == 1
    assert set(reads) == {"two.md"}


def test_initialize_skips_ddl_executescript_when_schema_is_current(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """initialize() runs on every search and index_status call. Once the
    database is initialized at SCHEMA_VERSION, subsequent initialize(force=False)
    calls must skip the 45-line CREATE TABLE/INDEX executescript."""
    from secondbrain_mcp.index.schema import initialize

    db = tmp_path / "index.db"
    conn1 = initialize(db)
    conn1.close()

    statements: list[str] = []
    real_connect = sqlite3.connect

    def tracing_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", tracing_connect)
    conn2 = initialize(db)
    conn2.close()

    ddl = [s for s in statements if "CREATE TABLE" in s or "CREATE INDEX" in s]
    assert ddl == [], f"warm initialize() must skip DDL executescript, ran: {ddl}"

