"""Review queue: surface what is waiting on a human.

The production system accumulated decisions nobody ever saw: two persona
candidates unconfirmed since 2026-09-18, every cleanup review still marked
``awaiting-user`` from 2026-08, and nothing in any tool's output that would
prompt someone to look. A queue tool makes the backlog visible at the moment a
conversation touches the knowledge base, instead of waiting in a folder.

This module reads only; confirmation happens through the normal write tools.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..contracts import ReviewQueueResponse

PERSONA_CANDIDATES = "40_Persona/Model/candidates.md"
CLEANUP_LATEST = "90_Agent/review/cleanup-candidates-latest.json"
INBOX_PREFIX = "00_Inbox/"

PENDING_MARKER = re.compile(r"^- \[ \]\s*(.+)$", re.MULTILINE)


@dataclass(slots=True)
class ReviewService:
    root: Path
    inbox_aging_days: int = 90

    def queue(self, *, older_than_days: int = 0, limit: int = 50) -> dict:
        items: list[dict] = []
        items.extend(self._persona_candidates())
        items.extend(self._cleanup_candidates())
        items.extend(self._aging_inbox(older_than_days=older_than_days))
        # Items with an unknown age (a missing scan) sort last rather than
        # crashing the comparison against integer ages.
        items.sort(
            key=lambda item: (
                item.get("age_days") is None,
                -(item.get("age_days") or 0),
            )
        )
        now = datetime.now(timezone.utc)
        for item in items:
            item.setdefault("age_days", None)
        return ReviewQueueResponse(
            generated_at=now.isoformat(),
            total=len(items),
            count=min(len(items), max(1, limit)),
            items=items[: max(1, limit)],
        ).model_dump(exclude_unset=True)

    # ---------- sources ----------

    def _persona_candidates(self) -> list[dict]:
        file = self.root / PERSONA_CANDIDATES
        if not file.exists():
            # A missing file is a state worth reporting (same reasoning as
            # cleanup_scan_missing): returning [] silently hid the fact that
            # persona decisions have nowhere recorded.
            return [
                {
                    "kind": "persona_candidates_missing",
                    "summary": "Persona candidates file has not been created",
                    "source": PERSONA_CANDIDATES,
                    "age_days": None,
                    "action": "Create it with note_create when a persona candidate is proposed",
                }
            ]
        try:
            content = file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            # A user-editable file saved in the wrong encoding used to crash
            # the whole queue with a bare UnicodeDecodeError; report it so the
            # rest of the queue stays reachable.
            return [
                {
                    "kind": "persona_candidates_invalid",
                    "summary": "Persona candidates file is not valid UTF-8",
                    "source": PERSONA_CANDIDATES,
                    "age_days": None,
                    "action": "Re-save it as UTF-8, then re-run review_queue",
                }
            ]
        updated = _frontmatter_value(content, "updated_at")
        age = _age_days(updated)
        return [
            {
                "kind": "persona_candidate",
                "summary": match.group(1).strip(),
                "source": PERSONA_CANDIDATES,
                "age_days": age,
                # The action must name a tool that exists. The previous text
                # pointed at "personality tools" the Python core never
                # implemented, so the two oldest decisions in the vault had no
                # way to be resolved by any caller — visible, and permanently
                # stuck.
                "action": (
                    "Decide, then record it with note_patch on "
                    f"{PERSONA_CANDIDATES} (tick the checkbox), passing "
                    "expected_hash from note_read"
                ),
            }
            for match in PENDING_MARKER.finditer(content)
        ]

    def _cleanup_candidates(self) -> list[dict]:
        file = self.root / CLEANUP_LATEST
        if not file.exists():
            # A missing scan is a state worth reporting, not an exception: the
            # production tool simply threw and told the caller to run a script.
            return [
                {
                    "kind": "cleanup_scan_missing",
                    "summary": "Nightly cleanup scan has not produced a candidate list",
                    "source": CLEANUP_LATEST,
                    "age_days": None,
                    "action": "Run the nightly collector, or ignore if cleanup is not in use",
                }
            ]
        try:
            raw = file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            # Same guard as _persona_candidates: the nightly collector's output
            # is machine-written, but a bad encoding must not take the queue
            # down with a bare exception.
            return [
                {
                    "kind": "cleanup_scan_invalid",
                    "summary": "Cleanup candidate file is not valid UTF-8",
                    "source": CLEANUP_LATEST,
                    "age_days": None,
                    "action": "Re-run the nightly collector",
                }
            ]
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return [
                {
                    "kind": "cleanup_scan_invalid",
                    "summary": "Cleanup candidate file is not valid JSON",
                    "source": CLEANUP_LATEST,
                    "age_days": None,
                    "action": "Re-run the nightly collector",
                }
            ]
        if not isinstance(data, dict):
            # Valid JSON is not enough: the file is untrusted input and the
            # collector writes an object, but a list (or any other shape)
            # crashed queue() with a bare AttributeError at data.get — the
            # sibling arm of the decode guard above. Same structured refusal.
            return [
                {
                    "kind": "cleanup_scan_invalid",
                    "summary": "Cleanup candidate file is not a JSON object",
                    "source": CLEANUP_LATEST,
                    "age_days": None,
                    "action": "Re-run the nightly collector",
                }
            ]
        # The untrusted boundary ends here: decode, encoding and object-ness
        # are guarded above, but a machine-written entry with a wrong-typed
        # field (category=5) used to reach ReviewItemDetail's str|None and
        # turn the whole queue into an opaque tool error, and a non-string
        # generated_at crashed _age_days at stamp.replace. A field-level
        # violation means the writer is broken: the file gets the same
        # structured refusal a decode failure produces, never a crash.
        candidates = data.get("candidates", [])
        if not isinstance(candidates, list) or any(
            not isinstance(candidate, dict)
            or not _is_optional_str(candidate.get("category"))
            or not _is_optional_str(candidate.get("reason"))
            for candidate in candidates
        ):
            return [
                {
                    "kind": "cleanup_scan_invalid",
                    "summary": "Cleanup candidate file has malformed entries",
                    "source": CLEANUP_LATEST,
                    "age_days": None,
                    "action": "Re-run the nightly collector",
                }
            ]
        generated = data.get("generated_at")
        age = _age_days(generated if isinstance(generated, str) else None)
        items: list[dict] = []
        for candidate in candidates[:50]:
            items.append(
                {
                    "kind": "cleanup_candidate",
                    "summary": f"{candidate.get('category')}: {candidate.get('note')}",
                    "source": CLEANUP_LATEST,
                    "age_days": age,
                    "action": "Archive with archive() after review, or leave in place",
                    "detail": {
                        "category": candidate.get("category"),
                        "reason": candidate.get("reason"),
                    },
                }
            )
        return items

    def _aging_inbox(self, *, older_than_days: int) -> list[dict]:
        inbox = self.root / INBOX_PREFIX
        if not inbox.exists():
            return []
        threshold = older_than_days if older_than_days > 0 else self.inbox_aging_days
        items: list[dict] = []
        for file in inbox.rglob("*.md"):
            content = file.read_text(encoding="utf-8", errors="replace")
            status = (_frontmatter_value(content, "status") or "").strip().lower()
            if status and status != "inbox":
                continue
            modified = datetime.fromtimestamp(file.stat().st_mtime, timezone.utc)
            age = (datetime.now(timezone.utc) - modified).days
            if age < threshold:
                continue
            items.append(
                {
                    "kind": "inbox_aging",
                    "summary": file.relative_to(self.root).as_posix(),
                    "source": "00_Inbox",
                    "age_days": age,
                    "action": "Promote into a project/area, or archive if superseded",
                }
            )
        return items


def _frontmatter_value(content: str, key: str) -> str | None:
    if not content.startswith("---"):
        return None
    end = content.find("\n---", 3)
    if end < 0:
        return None
    pattern = re.compile(rf"^{re.escape(key)}:\s*(.+)$", re.MULTILINE)
    match = pattern.search(content[:end])
    return match.group(1).strip().strip('"').strip("'") if match else None


def _is_optional_str(value: object) -> bool:
    return value is None or isinstance(value, str)


def _age_days(stamp: str | None) -> int | None:
    if not stamp:
        return None
    normalized = stamp.replace("Z", "+00:00")
    try:
        then = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if then.tzinfo is None:
        then = then.replace(tzinfo=timezone.utc)
    return max(0, (datetime.now(timezone.utc) - then).days)
