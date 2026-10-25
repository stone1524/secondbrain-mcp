"""The ``error`` field of an ``unreadable`` list_batches placeholder is
MCP-visible, and a manifest is untrusted input — a file on disk that any
process with vault access could have written. Raw exception text must never
cross that boundary: ``str(OSError)`` embeds the absolute file path, and
``str(UnicodeDecodeError)`` quotes the offending bytes from the very file it
failed to read. The placeholder's ``error`` carries only the exception type
name plus a structural summary (line/column for JSON, byte range for decode
failures, errno for OS errors) — never content fragments, never paths.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from secondbrain_mcp.core.audit import AuditLog
from secondbrain_mcp.core.errors import InvalidArguments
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


BAD_JSON_BODY = (
    r'{"batch_id": "batch-leak", "entries": [{"from": "00_Inbox/note.md", '
    r'"hash": "sha256:PRIVATE-CONTENT-9f2a1b", '
    r'"origin": "C:\Users\15248\95_Private\secret.md"}],}'
)


def test_bad_json_placeholder_error_is_type_name_plus_position_only(tmp_path: Path) -> None:
    """A bad-JSON manifest whose body is full of path- and content-shaped
    text must surface a placeholder whose error is the exception type name
    plus the line/column position — nothing else. No body fragment, no path,
    and no growth beyond the bounded shape (a raw ``str(error)`` passthrough
    fails the shape half today: it prepends the parser's own message)."""
    service = make_service(tmp_path)
    manifests = service.manifest_root
    manifests.mkdir(parents=True)
    (manifests / "batch-leak.json").write_text(BAD_JSON_BODY, encoding="utf-8")

    listed = service.list_batches()
    assert len(listed) == 1
    entry = listed[0]
    # Placeholder shape is unchanged: same keys, zeroed counts.
    assert set(entry) == {"batch_id", "at", "state", "entries", "restored", "error"}
    assert entry["batch_id"] == "batch-leak"
    assert entry["at"] is None
    assert entry["state"] == "unreadable"
    assert entry["entries"] == 0
    assert entry["restored"] == 0
    # Type name + position summary; no content fragments, no paths.
    assert entry["error"].startswith("JSONDecodeError:")
    assert re.search(r"line \d+ column \d+ \(char \d+\)", entry["error"])
    assert "PRIVATE-CONTENT-9f2a1b" not in entry["error"]
    assert "95_Private" not in entry["error"]
    assert "secret.md" not in entry["error"]
    assert re.fullmatch(r"JSONDecodeError: line \d+ column \d+ \(char \d+\)", entry["error"])


def test_oserror_placeholder_error_excludes_the_absolute_path(tmp_path: Path, monkeypatch) -> None:
    """``str(FileNotFoundError)`` embeds the absolute path it tried to open;
    that path must never reach the MCP-visible error field."""
    service = make_service(tmp_path)
    manifests = service.manifest_root
    manifests.mkdir(parents=True)
    (manifests / "batch-oserror.json").write_text("{}", encoding="utf-8")

    leak_path = r"C:\Users\15248\95_Private\.manifests\batch-oserror.json"
    original_read_text = Path.read_text

    def fake_read_text(self, *args, **kwargs):
        if self.name.startswith("batch-"):
            raise FileNotFoundError(2, "No such file or directory", leak_path)
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)

    entry = service.list_batches()[0]
    assert entry["state"] == "unreadable"
    # Type name + errno summary; no path fragments of any shape.
    assert entry["error"].startswith("FileNotFoundError:")
    assert "errno 2" in entry["error"]
    assert leak_path not in entry["error"]
    assert "95_Private" not in entry["error"]
    assert ".manifests" not in entry["error"]


def test_unicode_decode_placeholder_error_carries_no_content_bytes(
    tmp_path: Path, monkeypatch
) -> None:
    """``str(UnicodeDecodeError)`` quotes the offending byte values from the
    very file it failed to read; the error field keeps only the codec-level
    reason and the byte positions."""
    service = make_service(tmp_path)
    manifests = service.manifest_root
    manifests.mkdir(parents=True)
    (manifests / "batch-binary.json").write_text("{}", encoding="utf-8")

    body = (
        b'{"entries": [{"from": "C:\\\\Users\\\\15248\\\\95_Private\\\\secret.md", '
        b'"hash": "PRIVATE-CONTENT-9f2a1b", "x": \xff]}'
    )
    bad_at = body.index(b"\xff")
    original_read_text = Path.read_text

    def fake_read_text(self, *args, **kwargs):
        if self.name.startswith("batch-"):
            raise UnicodeDecodeError("utf-8", body, bad_at, bad_at + 1, "invalid start byte")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)

    entry = service.list_batches()[0]
    assert entry["state"] == "unreadable"
    assert entry["error"].startswith("UnicodeDecodeError:")
    assert "PRIVATE-CONTENT-9f2a1b" not in entry["error"]
    assert "95_Private" not in entry["error"]
    assert "0xff" not in entry["error"]


def test_healthy_batch_entries_keep_their_exact_shape(tmp_path: Path) -> None:
    """Convergence guard: readable manifests keep the exact entry shape and
    values — batch_id/at/state/entries/restored, no ``error`` key."""
    service = make_service(tmp_path)
    manifests = service.manifest_root
    manifests.mkdir(parents=True)
    (manifests / "batch-20260101-good.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "batch_id": "batch-20260101-good",
                "at": "2026-01-01T00:00:00",
                "state": "complete",
                "entries": [
                    {"from": "00_Inbox/a.md", "to": "98_Archive/Review/manual/a.md", "hash": "x"}
                ],
                "restores": [{"at": "2026-01-02T00:00:00", "count": 1, "notes": ["00_Inbox/a.md"]}],
            }
        ),
        encoding="utf-8",
    )
    assert service.list_batches() == [
        {
            "batch_id": "batch-20260101-good",
            "at": "2026-01-01T00:00:00",
            "state": "complete",
            "entries": 1,
            "restored": 1,
        }
    ]


def test_restore_refusal_error_excludes_the_manifest_absolute_path(
    tmp_path: Path, monkeypatch
) -> None:
    """restore() refuses an unreadable manifest with an InvalidArguments whose
    message is MCP-visible, and the round-10 list_batches convergence rules
    bind this side too: type name plus a bounded structural summary — never
    the manifest's absolute path (``str(OSError)`` embeds it) and never the
    raw ``str(error)`` text."""
    service = make_service(tmp_path)
    manifests = service.manifest_root
    manifests.mkdir(parents=True)
    (manifests / "batch-restore-leak.json").write_text("{}", encoding="utf-8")

    leak_path = str((manifests / "batch-restore-leak.json").resolve())
    original_read_text = Path.read_text

    def fake_read_text(self, *args, **kwargs):
        if self.name == "batch-restore-leak.json":
            raise FileNotFoundError(2, "No such file or directory", leak_path)
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)

    with pytest.raises(InvalidArguments) as raised:
        service.restore("batch-restore-leak")
    message = str(raised.value)
    # The batch identifier stays (it names the manifest), the path does not.
    assert "batch-restore-leak.json" in message, message
    assert leak_path not in message, message
    # No raw ``str(OSError)`` passthrough: the "[Errno ...]" prefix and the
    # trailing ": 'path'" it carries must both be gone.
    assert "[Errno" not in message, message
    # Type name + bounded summary, exactly the list_batches vocabulary.
    assert re.search(
        r"FileNotFoundError: errno 2: No such file or directory\)", message
    ), message
