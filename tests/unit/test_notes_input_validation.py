"""Overlong path components must return structured INVALID_ARGUMENTS, not OSError.

Windows refuses to materialize any single path component longer than 255 UTF-16
code units, and the refusal surfaces as a raw ``builtins.OSError [Errno 22]``
at the ``os.open``/``os.replace`` call. Measured on the unfixed code this
session (tmp/round8 probe_extra.py PROBE F, re-run verbatim):

    PROBE F note_create RAISED-OUT of dispatch: builtins.OSError - [Errno 22] Invalid argument: ...

``dispatch`` (adapters/mcp_stdio.py) catches only ``GatewayError``/``TypeError``,
so the wire path degraded to the SDK's opaque "Error executing tool" — the
exact failure the error contract exists to prevent. Reachable on Windows with
deep vault paths and long Chinese titles. Every assertion here goes through
``dispatch`` and checks the payload's error code, never a Python exception.

Round 11 adds two families. (d) pins the collision-dedup window where the
dedup candidate itself can exceed the 255-unit limit (M1) and the UTF-16
wording of the overlong-component message (M6). (e) anchors the notes.py
statements the round-11 coverage run never executed. Those sections also use
``pytest.raises`` and the service boundary where that IS the contract: read()'s
defensive handlers re-raise by design, and two service guards sit one layer
below schema enums the wire already enforces.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import secondbrain_mcp.services.notes as notes_service
from secondbrain_mcp.adapters.mcp_stdio import build_registry, dispatch
from secondbrain_mcp.core.audit import AuditLog
from secondbrain_mcp.core.config import Settings
from secondbrain_mcp.core.errors import InvalidArguments
from secondbrain_mcp.core.locking import FileLock, LockConflictError
from secondbrain_mcp.core.policy import NotePath
from secondbrain_mcp.services.notes import (
    MAX_COMPONENT_UTF16_UNITS,
    NoteService,
    assert_component_lengths,
    yaml_scalar,
)

LONG_NAME = "n" * 300 + ".md"  # single component: a 300-character stem, 303 chars total


def utf16_units(text: str) -> int:
    """The count the per-component limit is expressed in, matching notes.py."""
    return len(text) + sum(1 for char in text if ord(char) > 0xFFFF)


def make_settings(
    tmp_path: Path, *, inbox_folders: tuple[str, ...] = ("Web", "Conversations", "Files")
) -> Settings:
    vault = tmp_path / "vault"
    (vault / "00_Inbox/Web").mkdir(parents=True, exist_ok=True)
    state = tmp_path / "state"
    return Settings(
        vault_root=vault.resolve(),
        state_root=state,
        agent_label="test",
        rag_db=state / "index.db",
        audit_log=state / "logs" / "gateway-audit.jsonl",
        lock_dir=state / "locks",
        inbox_folders=inbox_folders,
    )


def make_service(tmp_path: Path) -> NoteService:
    """Direct service handle for guards the published schema hides from the wire."""
    settings = make_settings(tmp_path)
    return NoteService(
        root=settings.vault_root,
        inbox_folders=settings.inbox_folders,
        lock_dir=settings.lock_dir,
        audit=AuditLog(settings.audit_log),
    )


# ---------- (a) note_create: both the new-name and the overwrite path ----------


def test_a_create_new_name_replies_structured_error_for_overlong_component(
    tmp_path: Path,
) -> None:
    """The PROBE F scenario: note_create with a 300-character filename stem
    must answer through dispatch with INVALID_ARGUMENTS naming the
    per-component limit, instead of a raw OSError [Errno 22] escaping to the SDK."""
    registry, settings = build_registry(make_settings(tmp_path))

    payload = dispatch(
        "note_create", {"folder": "Web", "filename": LONG_NAME, "content": "x"}, registry
    )

    assert payload.get("isError") is True, payload
    assert payload["error"]["code"] == "INVALID_ARGUMENTS", payload
    assert str(MAX_COMPONENT_UTF16_UNITS) in payload["error"]["message"], payload
    assert not list((settings.vault_root / "00_Inbox" / "Web").iterdir()), (
        "a refused create must not leave a file behind"
    )


def test_a_create_overwrite_path_replies_structured_error_for_overlong_component(
    tmp_path: Path,
) -> None:
    """The overwrite branch shares the destination the new-name branch validates:
    an overlong filename there must get the same structured refusal, not an
    OSError from the locked write."""
    registry, _ = build_registry(make_settings(tmp_path))

    payload = dispatch(
        "note_create",
        {"folder": "Web", "filename": LONG_NAME, "content": "x", "overwrite": True},
        registry,
    )

    assert payload.get("isError") is True, payload
    assert payload["error"]["code"] == "INVALID_ARGUMENTS", payload
    assert str(MAX_COMPONENT_UTF16_UNITS) in payload["error"]["message"], payload


# ---------- (b) note_move: overlong destination (no probe existed for this arm) ----------


def test_b_move_to_overlong_destination_replies_structured_error(tmp_path: Path) -> None:
    """Moving a real note onto a 300-character filename must refuse with
    INVALID_ARGUMENTS before the target lock, and leave the source in place —
    os.replace on the unfixed code raised the same raw OSError as create."""
    registry, settings = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "origin.md", "content": "x"}, registry
    )
    assert created.get("isError") is not True, created

    payload = dispatch(
        "note_move",
        {
            "note": "00_Inbox/Web/origin.md",
            "destination": f"00_Inbox/Web/{LONG_NAME}",
            "expected_hash": created["hash"],
        },
        registry,
    )

    assert payload.get("isError") is True, payload
    assert payload["error"]["code"] == "INVALID_ARGUMENTS", payload
    assert (settings.vault_root / "00_Inbox" / "Web" / "origin.md").exists(), (
        "a refused move must leave the source untouched"
    )


# ---------- (c) behavior that must not change ----------


def test_c_normal_length_create_still_creates_and_dedups(tmp_path: Path) -> None:
    """The guard must not touch the existing contract: a normal-length name
    creates, and a collision still gets the numeric-suffix rename instead of a
    refusal."""
    registry, settings = build_registry(make_settings(tmp_path))

    first = dispatch(
        "note_create", {"folder": "Web", "filename": "monthly.md", "content": "one"}, registry
    )
    second = dispatch(
        "note_create", {"folder": "Web", "filename": "monthly.md", "content": "two"}, registry
    )

    assert first.get("isError") is not True, first
    assert first["created"] == "00_Inbox/Web/monthly.md"
    assert second.get("isError") is not True, second
    assert second["created"] == "00_Inbox/Web/monthly-2.md"
    assert (settings.vault_root / "00_Inbox" / "Web" / "monthly.md").exists()
    assert (settings.vault_root / "00_Inbox" / "Web" / "monthly-2.md").exists()


def test_c_limit_counts_utf16_units_not_python_characters() -> None:
    """The filesystem limit is 255 UTF-16 code units, so 128 astral characters
    (256 units) are just as unaddressable as 300 ASCII ones even though
    ``len()`` reports 128. The arithmetic must see what NTFS sees."""
    astral = "\U0001f600" * 128  # 128 code points, 256 UTF-16 units

    with pytest.raises(InvalidArguments):
        assert_component_lengths(f"00_Inbox/Web/{astral}.md")
    # 252 + ".md" = exactly 255 units: the boundary itself stays acceptable.
    assert_component_lengths(f"00_Inbox/Web/{'b' * 252}.md")


def test_c_limit_checks_every_component_not_only_the_last() -> None:
    """A directory component can be the overlong one (deep paths plus long
    titles); the guard walks every component of the vault-relative path."""
    with pytest.raises(InvalidArguments):
        assert_component_lengths(f"00_Inbox/{'d' * 300}/ok.md")


# ---------- (d) M1: the collision dedup candidate can exceed the component limit ----------
#
# The dedup candidate appends "-{index}" to the caller's stem, so a name that
# passed the per-component gate on its own can overflow it one collision later:
# a 252-unit stem is 255 units with ".md" (accepted), but "stem-2.md" is 257.
# Re-run verbatim on the unfixed code (tmp/round11/repro_m1_m6.py, archived as
# repro_m1_m6-before.log):
#
#   M1 stem=252 first create: isError= None | created= 00_Inbox/Web/nnn…
#   M1 stem=252 second create: ESCAPED=YES -> builtins.OSError | text= [Errno 22] Invalid argument: …
#
# dispatch() catches only GatewayError/TypeError, so the wire path degraded to
# the SDK's opaque "Error executing tool". The fix pre-shrinks the stem per
# candidate so the suffix always fits; these assertions pin that contract.


def test_d_stem_250_collision_still_dedups_with_the_exact_minus_two_name(
    tmp_path: Path,
) -> None:
    """250 units + "-2.md" is exactly 255: the boundary stem keeps its exact
    dedup name, no shrinking needed."""
    registry, settings = build_registry(make_settings(tmp_path))
    name = "m" * 250 + ".md"

    first = dispatch(
        "note_create", {"folder": "Web", "filename": name, "content": "v1"}, registry
    )
    second = dispatch(
        "note_create", {"folder": "Web", "filename": name, "content": "v2"}, registry
    )

    assert first.get("isError") is not True, first
    assert second.get("isError") is not True, second
    assert second["created"] == f"00_Inbox/Web/{'m' * 250}-2.md", second
    assert utf16_units(f"{'m' * 250}-2.md") == MAX_COMPONENT_UTF16_UNITS
    assert (settings.vault_root / second["created"]).read_text(encoding="utf-8") == "v2"


@pytest.mark.parametrize("units", [251, 252])
def test_d_stem_251_to_252_collision_dedups_by_pre_shrinking_the_stem(
    tmp_path: Path, units: int
) -> None:
    """The trigger window: the first create fits (units + ".md" <= 255) but the
    "-2" candidate cannot. The second create must dedup successfully on a
    pre-shrunk stem — never raise the raw OSError that escaped dispatch."""
    registry, settings = build_registry(make_settings(tmp_path))
    name = "m" * units + ".md"

    first = dispatch(
        "note_create", {"folder": "Web", "filename": name, "content": "v1"}, registry
    )
    second = dispatch(
        "note_create", {"folder": "Web", "filename": name, "content": "v2"}, registry
    )

    assert first.get("isError") is not True, first
    assert second.get("isError") is not True, second
    assert second["created"].endswith("-2.md"), second
    stem = second["created"].rsplit("/", 1)[1][: -len("-2.md")]
    assert utf16_units(f"{stem}-2.md") <= MAX_COMPONENT_UTF16_UNITS
    assert stem != "m" * units, "the stem must have been shrunk to make room"
    assert (settings.vault_root / second["created"]).read_text(encoding="utf-8") == "v2"


@pytest.mark.parametrize("units", [253, 254])
def test_d_stem_253_to_254_collision_never_reaches_a_raw_os_error(
    tmp_path: Path, units: int
) -> None:
    """Above the window even the first create is refused structurally; both
    attempts must answer INVALID_ARGUMENTS through dispatch, never OSError."""
    registry, _ = build_registry(make_settings(tmp_path))
    name = "m" * units + ".md"

    first = dispatch(
        "note_create", {"folder": "Web", "filename": name, "content": "v1"}, registry
    )
    second = dispatch(
        "note_create", {"folder": "Web", "filename": name, "content": "v2"}, registry
    )

    assert first["error"]["code"] == "INVALID_ARGUMENTS", first
    assert second["error"]["code"] == "INVALID_ARGUMENTS", second


@pytest.mark.skipif(
    sys.platform != "win32",
    reason="POSIX ext4 NAME_MAX is 255 UTF-8 bytes; 126 astral chars (507 bytes) cannot materialize",
)
def test_d_astral_stem_collision_dedups_by_pre_shrinking_too(tmp_path: Path) -> None:
    """126 astral characters are 252 UTF-16 units: inside the same trigger
    window, and the shrink must cut on character boundaries (a lone surrogate
    in a filename is unencodable)."""
    registry, settings = build_registry(make_settings(tmp_path))
    name = "\U0001f600" * 126 + ".md"

    first = dispatch(
        "note_create", {"folder": "Web", "filename": name, "content": "v1"}, registry
    )
    second = dispatch(
        "note_create", {"folder": "Web", "filename": name, "content": "v2"}, registry
    )

    assert first.get("isError") is not True, first
    assert second.get("isError") is not True, second
    component = second["created"].rsplit("/", 1)[1]
    assert component.endswith("-2.md"), second
    assert utf16_units(component) <= MAX_COMPONENT_UTF16_UNITS
    assert (settings.vault_root / second["created"]).read_text(encoding="utf-8") == "v2"


def test_d_overlong_component_message_counts_utf16_units_not_characters(
    tmp_path: Path,
) -> None:
    """Wording anchor (M6): the count is UTF-16 units — 130 astral characters
    are 263 of them — so saying "characters" misstates the very number the
    caller has to shorten. On the unfixed code the message read verbatim:
    '… is 263 characters, over the 255-UTF-16-unit per-component limit'."""
    registry, _ = build_registry(make_settings(tmp_path))

    payload = dispatch(
        "note_create",
        {"folder": "Web", "filename": "\U0001f600" * 130 + ".md", "content": "x"},
        registry,
    )

    assert payload["error"]["code"] == "INVALID_ARGUMENTS", payload
    assert "UTF-16 units" in payload["error"]["message"], payload
    assert "characters" not in payload["error"]["message"], payload


@pytest.mark.parametrize(
    "bad_path",
    ["00_Inbox/a.md:ads", "00_Inbox/CON.md", "00_Inbox/NUL.md", "00_Inbox/com1.md"],
)
def test_ntfs_ads_and_reserved_device_names_refused(tmp_path: Path, bad_path: str) -> None:
    registry, _ = build_registry(make_settings(tmp_path))
    res = dispatch("note_read", {"note": bad_path}, registry)
    assert res.get("isError") is True
    assert res["error"]["code"] == "PATH_DENIED"


def test_apply_frontmatter_strips_orphaned_block_sequence_items() -> None:
    from secondbrain_mcp.services.notes import apply_frontmatter

    before = "---\ntitle: Demo\ntags:\n  - old1\n  - old2\nstatus: active\n---\n\nBody\n"
    after = apply_frontmatter(before, {"tags": ["new1"]})
    assert "  - old1" not in after
    assert "  - old2" not in after
    assert 'tags: ["new1"]' in after
    assert "status: active" in after


# ---------- (e) service paths the suite never executed (coverage anchors) ----------
#
# The round-11 coverage run left exactly these notes.py statements unexecuted
# (tmp/round11/pytest-cov-r11.log): 128-133, 146-148, 160, 175-176, 181, 240,
# 246, 276, 292-294, 377, 382, 410-411, 424, 438, 455-463, 481, 496-497, 594,
# 622-624, 642, 644, 646, 653, 658. Each test below names the block it pins.
# Two guards cannot be reached through dispatch — the published schema enums
# (folder, operation) refuse the input one layer above the service check — so
# those are asserted at the service boundary directly.


def test_e_read_missing_note_reports_note_not_found_even_with_audit_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """notes.py:594 and the error-path outcome at :126. The read itself failed,
    so a broken audit sink must not replace NOTE_NOT_FOUND with an audit error —
    the swallow arm of _read_outcome."""
    registry, _ = build_registry(make_settings(tmp_path))

    def down(self, *args: object, **kwargs: object) -> str:
        raise RuntimeError("audit sink unavailable")

    monkeypatch.setattr(AuditLog, "record", down)
    payload = dispatch("note_read", {"note": "00_Inbox/Web/absent.md"}, registry)

    assert payload["isError"] is True, payload
    assert payload["error"]["code"] == "NOTE_NOT_FOUND", payload


def test_e_read_outcome_audit_failure_on_success_path_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """notes.py:146-148. The old ``sys.exc_info()[0] is None`` probe was
    evaluated inside its own except handler, where exc_info is never None, so
    the documented propagate arm was dead code and the success path silently
    swallowed audit-write failures — the same defect core/audit.py already
    fixed by passing the case explicitly. Red on the unfixed code: DID NOT
    RAISE."""
    registry, _ = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "audited.md", "content": "x"}, registry
    )
    assert created.get("isError") is not True, created

    def down(self, *args: object, **kwargs: object) -> str:
        raise RuntimeError("audit sink unavailable")

    monkeypatch.setattr(AuditLog, "record", down)
    with pytest.raises(RuntimeError, match="audit sink unavailable"):
        dispatch("note_read", {"note": created["created"]}, registry)


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (LockConflictError("another agent holds the note"), LockConflictError),
        (ValueError("the read exploded"), ValueError),
    ],
)
def test_e_read_failure_handlers_record_then_reraise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raised: Exception,
    expected: type[Exception],
) -> None:
    """notes.py:128-133. read() takes no lock, so these handlers are defensive;
    they are exercised by injecting the failure at the read itself. Both must
    record their outcome line and re-raise the caller's actual exception."""
    registry, _ = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "wedge.md", "content": "x"}, registry
    )
    assert created.get("isError") is not True, created

    def wedged(path: object) -> str:
        raise raised

    monkeypatch.setattr(notes_service, "read_preserving_newlines", wedged)
    with pytest.raises(expected):
        dispatch("note_read", {"note": created["created"]}, registry)


def test_e_list_missing_folder_reports_note_not_found(tmp_path: Path) -> None:
    """notes.py:160."""
    registry, _ = build_registry(make_settings(tmp_path))

    payload = dispatch("note_list", {"folder": "NoSuch"}, registry)

    assert payload["isError"] is True, payload
    assert payload["error"]["code"] == "NOTE_NOT_FOUND", payload


def test_e_list_pattern_filters_non_matching_entries(tmp_path: Path) -> None:
    """notes.py:181 — the pattern arm of the walk filter."""
    registry, _ = build_registry(make_settings(tmp_path))
    for name in ("alpha.md", "beta.md"):
        created = dispatch(
            "note_create", {"folder": "Web", "filename": name, "content": "x"}, registry
        )
        assert created.get("isError") is not True, created

    payload = dispatch("note_list", {"folder": "00_Inbox/Web", "pattern": "alpha"}, registry)

    assert payload.get("isError") is not True, payload
    assert [item["note"] for item in payload["notes"]] == ["00_Inbox/Web/alpha.md"], payload


def test_e_list_walk_survives_entries_that_fail_path_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """notes.py:175-176. Windows makes genuinely unaddressable names invisible
    to os.walk, so the guard is exercised by injecting one malformed entry: the
    walk must skip it and still list the real notes."""
    registry, settings = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "kept.md", "content": "x"}, registry
    )
    assert created.get("isError") is not True, created
    (settings.vault_root / "00_Inbox" / "Web" / "poison.md").write_text("x", encoding="utf-8")
    real_from_disk = NotePath.from_disk

    def flaky(root: Path, file: Path) -> NotePath:
        if file.name == "poison.md":
            raise ValueError("unaddressable on disk")
        return real_from_disk(root, file)

    monkeypatch.setattr(NotePath, "from_disk", staticmethod(flaky))
    payload = dispatch("note_list", {"folder": "00_Inbox/Web"}, registry)

    assert payload.get("isError") is not True, payload
    names = [item["note"] for item in payload["notes"]]
    assert "00_Inbox/Web/kept.md" in names, payload
    assert not any("poison" in name for name in names), payload


def test_e_create_rejects_a_folder_outside_the_configured_inboxes(tmp_path: Path) -> None:
    """notes.py:240. The published schema enum lists all three folders, so a
    narrowed Settings leaves "Conversations" schema-valid but service-invalid —
    the second line of defense gets its own structured refusal."""
    registry, _ = build_registry(make_settings(tmp_path, inbox_folders=("Web",)))

    payload = dispatch(
        "note_create",
        {"folder": "Conversations", "filename": "x.md", "content": "x"},
        registry,
    )

    assert payload["isError"] is True, payload
    assert payload["error"]["code"] == "INVALID_ARGUMENTS", payload


def test_e_create_requires_a_markdown_suffix(tmp_path: Path) -> None:
    """notes.py:246."""
    registry, _ = build_registry(make_settings(tmp_path))

    payload = dispatch(
        "note_create", {"folder": "Web", "filename": "x.txt", "content": "x"}, registry
    )

    assert payload["isError"] is True, payload
    assert payload["error"]["code"] == "INVALID_ARGUMENTS", payload


def test_e_overwrite_reports_lock_busy_instead_of_racing_the_writer(tmp_path: Path) -> None:
    """notes.py:276 — the overwrite branch's LOCK_BUSY translation."""
    registry, settings = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "ow.md", "content": "v1"}, registry
    )
    assert created.get("isError") is not True, created
    lock = FileLock(
        settings.lock_dir,
        settings.vault_root / "00_Inbox" / "Web" / "ow.md",
        relative_name="00_Inbox/Web/ow.md",
    )
    lock.acquire()
    try:
        payload = dispatch(
            "note_create",
            {
                "folder": "Web",
                "filename": "ow.md",
                "content": "v2",
                "overwrite": True,
                "expected_hash": created["hash"],
            },
            registry,
        )
        assert payload["isError"] is True, payload
        assert payload["error"]["code"] == "LOCK_BUSY", payload
        assert (settings.vault_root / "00_Inbox" / "Web" / "ow.md").read_text(
            encoding="utf-8"
        ) == "v1", "a refused overwrite must leave the note untouched"
    finally:
        lock.release()


def test_e_repeated_collision_walks_past_an_occupied_suffix(tmp_path: Path) -> None:
    """notes.py:292-294 — the dedup loop's own FileExistsError arm."""
    registry, _ = build_registry(make_settings(tmp_path))
    created = [
        dispatch("note_create", {"folder": "Web", "filename": "dup.md", "content": tag}, registry)
        for tag in ("v1", "v2", "v3")
    ]

    assert [item["created"] for item in created] == [
        "00_Inbox/Web/dup.md",
        "00_Inbox/Web/dup-2.md",
        "00_Inbox/Web/dup-3.md",
    ], created


def test_e_patch_rejects_unknown_operation_at_the_service_boundary(tmp_path: Path) -> None:
    """notes.py:377. The schema enum refuses a bogus operation one layer up, so
    the service's own guard is asserted directly."""
    service = make_service(tmp_path)
    created = service.create(folder="Web", filename="p.md", content="body")

    with pytest.raises(InvalidArguments):
        service.patch(
            created["created"],
            expected_hash=created["hash"],
            operation="bogus",
            target="body",
            content="new",
        )


def test_e_patch_requires_a_target_anchor(tmp_path: Path) -> None:
    """notes.py:382."""
    registry, _ = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "p.md", "content": "body"}, registry
    )

    payload = dispatch(
        "note_patch",
        {
            "note": created["created"],
            "expected_hash": created["hash"],
            "operation": "replace",
            "target": "",
            "content": "new",
        },
        registry,
    )

    assert payload["isError"] is True, payload
    assert payload["error"]["code"] == "INVALID_ARGUMENTS", payload


def test_e_patch_apply_reports_lock_busy(tmp_path: Path) -> None:
    """notes.py:410-411."""
    registry, settings = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "pl.md", "content": "body"}, registry
    )
    lock = FileLock(
        settings.lock_dir,
        settings.vault_root / "00_Inbox" / "Web" / "pl.md",
        relative_name="00_Inbox/Web/pl.md",
    )
    lock.acquire()
    try:
        payload = dispatch(
            "note_patch",
            {
                "note": created["created"],
                "expected_hash": created["hash"],
                "operation": "replace",
                "target": "body",
                "content": "new",
                "preview": False,
            },
            registry,
        )
        assert payload["isError"] is True, payload
        assert payload["error"]["code"] == "LOCK_BUSY", payload
    finally:
        lock.release()


def test_e_patch_replace_refuses_a_target_that_never_occurred(tmp_path: Path) -> None:
    """notes.py:424."""
    registry, _ = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "r.md", "content": "alpha beta"}, registry
    )

    payload = dispatch(
        "note_patch",
        {
            "note": created["created"],
            "expected_hash": created["hash"],
            "operation": "replace",
            "target": "gamma",
            "content": "new",
        },
        registry,
    )

    assert payload["isError"] is True, payload
    assert payload["error"]["code"] == "INVALID_ARGUMENTS", payload


def test_e_patch_replace_section_requires_a_unique_heading(tmp_path: Path) -> None:
    """notes.py:438 — a heading that matches zero times is refused, never
    silently treated as a body replace."""
    registry, _ = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "s.md", "content": "plain body"}, registry
    )

    payload = dispatch(
        "note_patch",
        {
            "note": created["created"],
            "expected_hash": created["hash"],
            "operation": "replace_section",
            "target": "Absent",
            "content": "new",
        },
        registry,
    )

    assert payload["isError"] is True, payload
    assert payload["error"]["code"] == "INVALID_ARGUMENTS", payload


def test_e_patch_insert_after_heading_appends_below_the_anchor(tmp_path: Path) -> None:
    """notes.py:455-463 success arm — the insert operation had no test at all."""
    registry, settings = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create",
        {"folder": "Web", "filename": "h.md", "content": "# Title\n\nbody\n"},
        registry,
    )

    payload = dispatch(
        "note_patch",
        {
            "note": created["created"],
            "expected_hash": created["hash"],
            "operation": "insert_after_heading",
            "target": "Title",
            "content": "inserted",
            "preview": False,
        },
        registry,
    )

    assert payload.get("isError") is not True, payload
    assert payload["applied"] is True, payload
    updated = (settings.vault_root / created["created"]).read_text(encoding="utf-8")
    assert updated.index("inserted") > updated.index("# Title"), updated


def test_e_patch_insert_after_heading_also_requires_a_unique_heading(
    tmp_path: Path,
) -> None:
    """notes.py:457-461 — the insert arm's own ambiguity refusal."""
    registry, _ = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create",
        {"folder": "Web", "filename": "h2.md", "content": "# Dup\n\none\n\n# Dup\n\ntwo\n"},
        registry,
    )

    payload = dispatch(
        "note_patch",
        {
            "note": created["created"],
            "expected_hash": created["hash"],
            "operation": "insert_after_heading",
            "target": "Dup",
            "content": "new",
        },
        registry,
    )

    assert payload["isError"] is True, payload
    assert payload["error"]["code"] == "INVALID_ARGUMENTS", payload


def test_e_meta_rejects_fields_outside_the_allowlist(tmp_path: Path) -> None:
    """notes.py:481."""
    registry, _ = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "m.md", "content": "body"}, registry
    )

    payload = dispatch(
        "note_meta",
        {
            "note": created["created"],
            "fields": {"evil": "x"},
            "expected_hash": created["hash"],
        },
        registry,
    )

    assert payload["isError"] is True, payload
    assert payload["error"]["code"] == "INVALID_ARGUMENTS", payload


def test_e_meta_reports_lock_busy(tmp_path: Path) -> None:
    """notes.py:496-497."""
    registry, settings = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "ml.md", "content": "body"}, registry
    )
    lock = FileLock(
        settings.lock_dir,
        settings.vault_root / "00_Inbox" / "Web" / "ml.md",
        relative_name="00_Inbox/Web/ml.md",
    )
    lock.acquire()
    try:
        payload = dispatch(
            "note_meta",
            {
                "note": created["created"],
                "fields": {"status": "inbox"},
                "expected_hash": created["hash"],
            },
            registry,
        )
        assert payload["isError"] is True, payload
        assert payload["error"]["code"] == "LOCK_BUSY", payload
    finally:
        lock.release()


@pytest.mark.parametrize("content", ["plain body, no frontmatter", "---\nstatus: inbox\n"])
def test_e_meta_refuses_missing_or_unterminated_frontmatter(
    tmp_path: Path, content: str
) -> None:
    """notes.py:653 (absent block) and :658 (unterminated block)."""
    registry, _ = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "fm.md", "content": content}, registry
    )

    payload = dispatch(
        "note_meta",
        {
            "note": created["created"],
            "fields": {"status": "inbox"},
            "expected_hash": created["hash"],
        },
        registry,
    )

    assert payload["isError"] is True, payload
    assert payload["error"]["code"] == "INVALID_ARGUMENTS", payload


def test_e_yaml_scalar_renders_primitives_the_way_a_human_writes_them() -> None:
    """notes.py:642/644/646 — bool, number, and list scalars."""
    assert yaml_scalar(True) == "true"
    assert yaml_scalar(False) == "false"
    assert yaml_scalar(3) == "3"
    assert yaml_scalar(2.5) == "2.5"
    assert yaml_scalar(["a", "b"]) == '["a", "b"]'


def test_e_digest_file_hashes_raw_bytes(tmp_path: Path) -> None:
    """notes.py:622-624 — digest_file over bytes must agree with the text hash
    the mutation returned (no newline translation on either side)."""
    registry, settings = build_registry(make_settings(tmp_path))
    created = dispatch(
        "note_create", {"folder": "Web", "filename": "dg.md", "content": "digest me"}, registry
    )
    assert created.get("isError") is not True, created

    file = settings.vault_root / created["created"]

    assert NoteService.digest_file(file).startswith(created["hash"]), created
    assert len(created["hash"]) == 16
