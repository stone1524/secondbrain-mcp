"""Single-source vault cleanup detector & objective auto-archiver.

Consolidates the former Node ``Bridge/collectors/cleanup-rules.mjs`` and
``auto-archive.mjs`` logic into the Python core so privacy boundaries
(``core/policy.py``), frontmatter/wikilink parsing (``index/graph.py``),
atomic rollback manifests (``services/archive.py``), and aging thresholds
(``INBOX_AGING_DAYS = 30``) have exactly one implementation.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ..core.atomic import write_atomic
from ..core.hashing import sha256_bytes
from ..core.policy import NotePath, VaultPathError, Zone, read_allowed
from ..index.graph import extract_wikilinks, link_matches_target, parse_frontmatter
from .archive import ArchiveService
from .review import CLEANUP_LATEST

INBOX_AGING_DAYS = 30
AGENT_STALE_DAYS = 180
OBJECTIVE_CATEGORIES = ("orphan_index", "exact_duplicate", "duplicate_source_index")
ALL_CATEGORIES = (
    *OBJECTIVE_CATEGORIES,
    "status_expired",
    "inbox_aging",
    "agent_generated_stale",
)
_EXCLUDED_ZONES = frozenset({Zone.PRIVATE, Zone.ARCHIVE, Zone.AUXILIARY, Zone.GENERATED})


@dataclass(slots=True)
class _Record:
    file: Path
    rel: str
    mtime: float
    size: int
    meta: dict
    digest: str
    links: list[str]


def detect_cleanup_candidates(
    vault_root: Path,
    *,
    inbox_aging_days: int = INBOX_AGING_DAYS,
    agent_stale_days: int = AGENT_STALE_DAYS,
) -> dict:
    """Scan standard vault notes (never 95_Private, .obsidian, 98_Archive,
    90_Agent, or GENERATED aggregates) and classify cleanup candidates."""
    resolved_root = Path(vault_root).resolve()
    now = datetime.now(timezone.utc)
    records: list[_Record] = []

    for directory, dirnames, filenames in os.walk(resolved_root):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d.lower() not in (".obsidian", "95_private", "98_archive", "90_agent", ".git")
        )
        for name in sorted(filenames):
            if not name.lower().endswith(".md"):
                continue
            file = Path(directory) / name
            try:
                np = NotePath.from_resolved_root(resolved_root, file)
            except (VaultPathError, ValueError):
                continue
            if not read_allowed(np.key) or np.zone in _EXCLUDED_ZONES:
                continue
            try:
                raw_bytes = file.read_bytes()
                stat = file.stat()
            except OSError:
                continue
            if not raw_bytes:
                continue
            text = raw_bytes.decode("utf-8", errors="replace")
            records.append(
                _Record(
                    file=file,
                    rel=np.rel,
                    mtime=stat.st_mtime,
                    size=stat.st_size,
                    meta=parse_frontmatter(text),
                    digest=sha256_bytes(raw_bytes),
                    links=extract_wikilinks(text),
                )
            )

    # Backlink counter using shared link_matches_target semantics
    ref_counts: dict[str, int] = {r.rel: 0 for r in records}
    for src in records:
        for link in src.links:
            for dst in records:
                if dst.rel != src.rel and link_matches_target(link, dst.rel):
                    ref_counts[dst.rel] += 1

    duplicate_groups: dict[str, list[_Record]] = {}
    source_groups: dict[str, list[_Record]] = {}
    for rec in records:
        duplicate_groups.setdefault(rec.digest, []).append(rec)
        src_hash = rec.meta.get("content_hash")
        if isinstance(src_hash, str) and src_hash:
            source_groups.setdefault(src_hash, []).append(rec)

    candidates: list[dict] = []
    flagged: set[str] = set()

    def add(
        rec: _Record,
        category: str,
        reason: str,
        confidence: str,
        recommendation: str,
        evidence: str,
        objective: bool,
    ) -> None:
        flagged.add(rec.rel)
        candidates.append(
            {
                "id": f"cleanup-{uuid4()}",
                "note": rec.rel,
                "category": category,
                "objective": objective,
                "reason": reason,
                "confidence": confidence,
                "recommendation": recommendation,
                "references": ref_counts.get(rec.rel, 0),
                "hash": rec.digest,
                "size": rec.size,
                "evidence": evidence,
                "updated_at": datetime.fromtimestamp(rec.mtime, timezone.utc).isoformat(),
            }
        )

    for group in duplicate_groups.values():
        if len(group) < 2:
            continue
        for rec in sorted(group, key=lambda r: r.rel)[1:]:
            add(
                rec,
                "exact_duplicate",
                "exact duplicate of first note in hash group",
                "high",
                "archive",
                f"duplicate_group:{rec.digest[-16:]}",
                True,
            )

    for group in source_groups.values():
        if len(group) < 2:
            continue
        for rec in sorted(group, key=lambda r: r.rel)[1:]:
            if rec.rel in flagged:
                continue
            add(
                rec,
                "duplicate_source_index",
                "duplicate source index entry",
                "high",
                "archive",
                f"duplicate_source:{str(rec.meta.get('content_hash', ''))[-16:]}",
                True,
            )

    for rec in records:
        if rec.rel in flagged:
            continue
        source_path = rec.meta.get("file_path") or rec.meta.get("source_path")
        refs = ref_counts.get(rec.rel, 0)
        status = str(rec.meta.get("status") or rec.meta.get("state") or "").strip().lower()
        age_days = max(0, int((now.timestamp() - rec.mtime) // 86400))

        if isinstance(source_path, str) and source_path and not Path(source_path).exists():
            add(
                rec,
                "orphan_index",
                "indexed source file missing",
                "high",
                "archive",
                "missing_source",
                True,
            )
        elif status in ("expired", "superseded"):
            add(
                rec,
                "status_expired",
                f"status={status}",
                "high",
                "archive",
                f"status:{status}",
                False,
            )
        elif rec.rel.startswith("00_Inbox/") and age_days >= inbox_aging_days:
            add(
                rec,
                "inbox_aging",
                f"inbox aged {age_days}d",
                "medium" if refs else "high",
                "keep" if refs else "archive",
                f"age_days:{age_days}",
                False,
            )
        elif rec.meta.get("agent_generated") is True and refs == 0 and age_days >= agent_stale_days:
            add(
                rec,
                "agent_generated_stale",
                f"stale agent note ({age_days}d, 0 backlinks)",
                "medium",
                "archive",
                f"age_days:{age_days}",
                False,
            )

    candidates.sort(key=lambda item: (item["category"], item["note"]))
    return {
        "generated_at": now.isoformat(),
        "scanned": len(records),
        "candidates": candidates,
    }


def run_auto_archive(
    vault_root: Path,
    archive_service: ArchiveService,
    *,
    enabled: bool = True,
    categories: list[str] | tuple[str, ...] = OBJECTIVE_CATEGORIES,
    max_per_run: int = 200,
    dry_run: bool = True,
    write_review_json: bool = True,
) -> dict:
    """Detect cleanup candidates, atomically auto-archive objective categories
    under ``98_Archive/Auto/<category>`` with pending->complete rollback
    manifests, and persist residual judgment candidates to
    ``90_Agent/review/cleanup-candidates-latest.json``."""
    scan = detect_cleanup_candidates(vault_root)
    allowed_cats = (
        [c for c in categories if c in OBJECTIVE_CATEGORIES] if enabled else []
    )
    objective = [c for c in scan["candidates"] if c["category"] in allowed_cats]
    limit = max(1, int(max_per_run))
    queued = objective[:limit]
    deferred = objective[limit:]

    archived_count = 0
    batch_id: str | None = None
    archived_notes: set[str] = set()
    moved_paths: list[str] = []

    if queued:
        auto_archiver = ArchiveService(
            root=archive_service.root,
            audit=archive_service.audit,
            archive_dirname=archive_service.archive_dirname,
            review_subdir="Auto",
            lock_dir=archive_service.lock_dir,
            stale_lock_seconds=archive_service.stale_lock_seconds,
        )
        requests = [
            {"note": c["note"], "hash": c["hash"], "category": c["category"]}
            for c in queued
        ]
        result = auto_archiver.archive(requests, dry_run=dry_run, verbosity="compact")
        archived_count = int(result.get("archived") or 0)
        batch_id = result.get("manifest")
        for item in result.get("results", ()):
            if item.get("status") == "archived":
                archived_notes.add(item["note"])
                moved_paths.append(item["note"])
                if item.get("destination"):
                    moved_paths.append(item["destination"])

    residual = [c for c in scan["candidates"] if c["note"] not in archived_notes]

    if not dry_run and write_review_json:
        latest_path = Path(vault_root) / CLEANUP_LATEST
        write_atomic(
            latest_path,
            json.dumps(
                {
                    "generated_at": scan["generated_at"],
                    "scanned": scan["scanned"],
                    "auto_archive": {
                        "at": datetime.now(timezone.utc).isoformat(),
                        "enabled": enabled,
                        "batch_id": batch_id,
                        "archived": archived_count,
                        "deferred_objective": len(deferred),
                    },
                    "candidates": residual,
                },
                ensure_ascii=False,
                indent=2,
            ),
        )

    residual_by_category: dict[str, int] = {}
    for c in residual:
        cat = c["category"]
        residual_by_category[cat] = residual_by_category.get(cat, 0) + 1

    return {
        "dry_run": dry_run,
        "scanned": scan["scanned"],
        "objective_total": len(objective),
        "archived": archived_count,
        "deferred_objective": len(deferred),
        "residual_candidates": len(residual),
        "residual_by_category": residual_by_category,
        "batch_id": batch_id,
        "moved_paths": moved_paths,
    }
