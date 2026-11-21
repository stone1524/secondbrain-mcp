"""Review-queue source guards: an unreadable source must surface, not crash.

Two production failures pinned here. A candidates.md saved in a non-UTF-8
encoding (GBK) made review_queue throw a bare UnicodeDecodeError at the caller —
the MCP SDK collapses that into an opaque tool error, so the rest of the queue
became unreachable. And when candidates.md did not exist at all, the arm
returned [] silently, hiding that persona decisions have nowhere recorded.
The contract mirrors cleanup_scan_missing / cleanup_scan_invalid: every source
contributes either its items or one visible structured item explaining why it
could not be read. The remaining tests close the coverage gap on the aging-inbox
scan and the timestamp parsing helpers (review.py's untested arms).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from secondbrain_mcp.services.review import ReviewService

_NOW = time.time()


def _seed(root: Path, *, inbox: bool = True) -> None:
    if inbox:
        (root / "00_Inbox/Web").mkdir(parents=True)
    (root / "40_Persona/Model").mkdir(parents=True)
    (root / "90_Agent/review").mkdir(parents=True)


# ---------- bad-encoding guards ----------


def test_queue_reports_gbk_candidates_file_instead_of_throwing(tmp_path: Path) -> None:
    root = tmp_path / "vault"
    _seed(root)
    # 0xC4 0xE3 0xBA 0xC3 is "你好" in GBK and invalid as UTF-8: the exact byte
    # sequence that crashed the production queue (REPRO1).
    (root / "40_Persona/Model/candidates.md").write_bytes(
        b"# candidates\n\n- [ ] \xc4\xe3\xba\xc3 unconfirmed persona\n"
    )
    payload = ReviewService(root=root).queue()
    kinds = [item["kind"] for item in payload["items"]]
    assert "persona_candidates_invalid" in kinds, payload


def test_queue_reports_gbk_cleanup_scan_instead_of_throwing(tmp_path: Path) -> None:
    root = tmp_path / "vault"
    _seed(root)
    (root / "90_Agent/review/cleanup-candidates-latest.json").write_bytes(
        b'{"generated_at": "\xc4\xe3\xba\xc3"}'
    )
    payload = ReviewService(root=root).queue()
    kinds = [item["kind"] for item in payload["items"]]
    assert "cleanup_scan_invalid" in kinds, payload


# ---------- missing-file guard ----------


def test_queue_reports_a_missing_persona_candidates_file(tmp_path: Path) -> None:
    root = tmp_path / "vault"
    _seed(root)
    payload = ReviewService(root=root).queue()
    missing = [
        item for item in payload["items"] if item["kind"] == "persona_candidates_missing"
    ]
    assert len(missing) == 1, payload
    assert missing[0]["source"] == "40_Persona/Model/candidates.md"
    assert missing[0]["age_days"] is None
    assert missing[0]["action"]


# ---------- structured-skip arms (coverage completion) ----------


def test_queue_reports_invalid_json_cleanup_scan(tmp_path: Path) -> None:
    root = tmp_path / "vault"
    _seed(root)
    (root / "90_Agent/review/cleanup-candidates-latest.json").write_text(
        "{not json", encoding="utf-8"
    )
    payload = ReviewService(root=root).queue()
    kinds = [item["kind"] for item in payload["items"]]
    assert "cleanup_scan_invalid" in kinds, payload


def test_queue_reports_a_non_object_cleanup_scan(tmp_path: Path) -> None:
    """Valid JSON is not enough: the cleanup file is untrusted input, and a
    list — the sibling shape the round-10 probe (probe_r10_review_json_type)
    replayed — sailed past the JSONDecodeError guard and crashed queue() with
    a bare AttributeError at ``data.get``. The queue must answer with the same
    structured refusal the decode failure produces, not a crash."""
    root = tmp_path / "vault"
    _seed(root)
    (root / "90_Agent/review/cleanup-candidates-latest.json").write_text(
        '["not", "an", "object"]', encoding="utf-8"
    )
    payload = ReviewService(root=root).queue()
    kinds = [item["kind"] for item in payload["items"]]
    assert "cleanup_scan_invalid" in kinds, payload


# ---------- field-level guards (the contract's str arms) ----------


def test_queue_reports_malformed_cleanup_candidate_entries(tmp_path: Path) -> None:
    """A machine-written candidate with a wrong-typed field (category=5) is
    the field-level sibling of the non-object guard: it used to reach
    ReviewItemDetail's str|None and turn the whole queue into an opaque tool
    error. The file gets the structured refusal, never a crash."""
    root = tmp_path / "vault"
    _seed(root)
    (root / "90_Agent/review/cleanup-candidates-latest.json").write_text(
        json.dumps(
            {
                "generated_at": "2026-11-21T00:00:00Z",
                "candidates": [{"category": 5, "note": "a.md", "reason": "stale"}],
            }
        ),
        encoding="utf-8",
    )
    payload = ReviewService(root=root).queue()
    kinds = [item["kind"] for item in payload["items"]]
    assert "cleanup_scan_invalid" in kinds, payload
    assert "cleanup_candidate" not in kinds, payload


def test_queue_reports_a_non_list_cleanup_candidates_container(tmp_path: Path) -> None:
    """candidates as a non-list used to die at the slice/iteration with a bare
    TypeError — the same untrusted file, the same structured refusal."""
    root = tmp_path / "vault"
    _seed(root)
    (root / "90_Agent/review/cleanup-candidates-latest.json").write_text(
        '{"generated_at": "2026-11-21T00:00:00Z", "candidates": {"a": 1}}',
        encoding="utf-8",
    )
    payload = ReviewService(root=root).queue()
    kinds = [item["kind"] for item in payload["items"]]
    assert "cleanup_scan_invalid" in kinds, payload


def test_queue_with_a_non_string_generated_stamp_reports_unknown_age(
    tmp_path: Path,
) -> None:
    """generated_at feeds _age_days(str.replace); a wrong-typed stamp used to
    crash the queue with a bare AttributeError. Entries with healthy fields
    keep flowing — only the age falls back to unknown."""
    root = tmp_path / "vault"
    _seed(root)
    (root / "90_Agent/review/cleanup-candidates-latest.json").write_text(
        json.dumps(
            {
                "generated_at": 12345,
                "candidates": [{"category": "c", "note": "a.md", "reason": "stale"}],
            }
        ),
        encoding="utf-8",
    )
    payload = ReviewService(root=root).queue()
    item = next(i for i in payload["items"] if i["kind"] == "cleanup_candidate")
    assert item["age_days"] is None, payload


# ---------- aging-inbox scan body ----------


def test_aging_inbox_surfaces_old_notes_only(tmp_path: Path) -> None:
    root = tmp_path / "vault"
    _seed(root)
    old = root / "00_Inbox/Web/old.md"
    old.write_text("# old\n\nPlain body without frontmatter.\n", encoding="utf-8")
    os.utime(old, (_NOW - 120 * 86400, _NOW - 120 * 86400))
    fresh = root / "00_Inbox/Web/fresh.md"
    fresh.write_text("# fresh\n", encoding="utf-8")
    os.utime(fresh, (_NOW, _NOW))
    done = root / "00_Inbox/Web/done.md"
    done.write_text("---\nstatus: archived\n---\n\n# done\n", encoding="utf-8")
    os.utime(done, (_NOW - 120 * 86400, _NOW - 120 * 86400))
    payload = ReviewService(root=root).queue(older_than_days=90)
    aging = [item for item in payload["items"] if item["kind"] == "inbox_aging"]
    assert [item["summary"] for item in aging] == ["00_Inbox/Web/old.md"]


def test_aging_inbox_without_an_inbox_folder_is_empty(tmp_path: Path) -> None:
    root = tmp_path / "vault"
    _seed(root, inbox=False)
    payload = ReviewService(root=root).queue()
    assert not any(item["kind"] == "inbox_aging" for item in payload["items"]), payload


def test_inbox_note_with_unterminated_frontmatter_is_still_aged(tmp_path: Path) -> None:
    root = tmp_path / "vault"
    _seed(root)
    note = root / "00_Inbox/Web/stuck.md"
    note.write_text("---\nstatus: inbox\n\nNo closing delimiter.\n", encoding="utf-8")
    os.utime(note, (_NOW - 120 * 86400, _NOW - 120 * 86400))
    payload = ReviewService(root=root).queue(older_than_days=90)
    aging = [item for item in payload["items"] if item["kind"] == "inbox_aging"]
    assert [item["summary"] for item in aging] == ["00_Inbox/Web/stuck.md"]


# ---------- timestamp parsing edges ----------


def test_persona_candidate_without_timestamp_reports_unknown_age(tmp_path: Path) -> None:
    root = tmp_path / "vault"
    _seed(root)
    (root / "40_Persona/Model/candidates.md").write_text(
        "# candidates\n\n- [ ] skills: unknown age\n", encoding="utf-8"
    )
    payload = ReviewService(root=root).queue()
    persona = next(item for item in payload["items"] if item["kind"] == "persona_candidate")
    assert persona["age_days"] is None


def test_persona_candidate_with_unparsable_timestamp_reports_unknown_age(
    tmp_path: Path,
) -> None:
    root = tmp_path / "vault"
    _seed(root)
    (root / "40_Persona/Model/candidates.md").write_text(
        "---\nupdated_at: not-a-timestamp\n---\n\n- [ ] skills: x\n", encoding="utf-8"
    )
    payload = ReviewService(root=root).queue()
    persona = next(item for item in payload["items"] if item["kind"] == "persona_candidate")
    assert persona["age_days"] is None


def test_persona_candidate_naive_timestamp_is_read_as_utc(tmp_path: Path) -> None:
    root = tmp_path / "vault"
    _seed(root)
    (root / "40_Persona/Model/candidates.md").write_text(
        "---\nupdated_at: 2026-09-18T00:00:00\n---\n\n- [ ] skills: x\n", encoding="utf-8"
    )
    payload = ReviewService(root=root).queue()
    persona = next(item for item in payload["items"] if item["kind"] == "persona_candidate")
    assert persona["age_days"] is not None and persona["age_days"] > 0
