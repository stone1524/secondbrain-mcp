"""L0 boot context compiler: dense machine-readable vault overview in 1 RPC.

Instead of burning 3-6 blind searches to discover what exists in a vault and
loading 15 tiny persona files one by one, an AI caller fetches ``vault_context``
once (or skips with ``known_etag`` in ~12 tokens) to obtain:

* ``persona``: compiled rules from readable ``40_Persona`` notes (excluding
  GENERATED audit/candidates and PRIVATE).
* ``catalog``: active non-stub, non-superseded notes as dense pipe-delimited
  lines ``path|type|status|tags|title|hash16``.
* ``review_counts``: compact ``{kind: count}`` pending-decision summary.
"""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from ..contracts import VaultContextResponse
from ..core.atomic import write_atomic
from ..core.hashing import sha256_text, short_hash
from ..core.policy import NotePath, VaultPathError, Zone, read_allowed, zone_of
from ..index.graph import load_superseded_map, parse_frontmatter
from ..index.schema import connect
from ..index.text import split_frontmatter
from .review import ReviewService

UNTRUSTED = "untrusted_note"
ALL_SECTIONS = ("persona", "catalog", "review")
_PERSONA_PREFIX = "40_Persona"
_MAX_PERSONA_CHARS_PER_FILE = 600


@dataclass(slots=True)
class ContextService:
    root: Path
    rag_db: Path
    review: ReviewService

    def snapshot(
        self,
        *,
        sections: list[str] | tuple[str, ...] | None = None,
        max_catalog: int = 100,
        include_archive: bool = False,
        known_etag: str | None = None,
        is_demo_vault: bool = False,
    ) -> dict:
        wanted = tuple(sections) if sections else ALL_SECTIONS
        payload: dict = {}
        if "persona" in wanted:
            payload["persona"] = self._compile_persona()
        if "catalog" in wanted:
            catalog_lines, total = self._compile_catalog(
                max_catalog=max(1, min(int(max_catalog), 500)),
                include_archive=include_archive,
            )
            payload["catalog"] = catalog_lines
            payload["catalog_total"] = total
        if "review" in wanted:
            payload["review_counts"] = self._compile_review_counts()

        etag = short_hash(
            sha256_text(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        )
        demo_field = {"is_demo_vault": True} if is_demo_vault else {}
        if known_etag and known_etag.strip().lower() == etag:
            return VaultContextResponse(
                etag=etag,
                unchanged=True,
                trust=UNTRUSTED,
                **demo_field,
            ).model_dump(exclude_unset=True)

        return VaultContextResponse(
            etag=etag,
            trust=UNTRUSTED,
            **payload,
            **demo_field,
        ).model_dump(exclude_unset=True)

    def write_compiled_files(self, state_root: Path) -> None:
        """Best-effort atomic compilation of ``persona.compact.txt`` and
        ``catalog.compact.txt`` into ``state_root`` for zero-RPC external reads."""
        try:
            state_root.mkdir(parents=True, exist_ok=True)
            persona_lines = self._compile_persona()
            catalog_lines, _ = self._compile_catalog(max_catalog=500, include_archive=False)
            write_atomic(state_root / "persona.compact.txt", "\n".join(persona_lines) + "\n")
            write_atomic(state_root / "catalog.compact.txt", "\n".join(catalog_lines) + "\n")
        except OSError:
            pass

    def _compile_persona(self) -> list[str]:
        persona_dir = self.root / _PERSONA_PREFIX
        if not persona_dir.exists():
            return []
        resolved_root = self.root.resolve()
        lines: list[str] = []
        files: list[Path] = []
        for directory, dirnames, filenames in os.walk(persona_dir):
            dirnames[:] = sorted(
                d for d in dirnames if d.lower() not in (".obsidian", "95_private")
            )
            for name in sorted(filenames):
                if name.lower().endswith(".md"):
                    files.append(Path(directory) / name)
        for file in files:
            try:
                np = NotePath.from_resolved_root(resolved_root, file)
            except (VaultPathError, ValueError):
                continue
            if not read_allowed(np.key) or np.zone in (Zone.PRIVATE, Zone.GENERATED):
                continue
            try:
                raw = file.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            fm = parse_frontmatter(raw)
            status = str(fm.get("status") or fm.get("state") or "").strip().lower()
            if status in ("superseded", "expired"):
                continue
            _, body = split_frontmatter(raw)
            compact_parts: list[str] = []
            for raw_line in body.splitlines():
                stripped = raw_line.strip()
                if not stripped or stripped.startswith(">"):
                    continue
                if stripped.startswith("#"):
                    heading = stripped.lstrip("#").strip()
                    if heading:
                        compact_parts.append(f"[{heading}]")
                    continue
                compact_parts.append(stripped.lstrip("-* ").strip())
            if not compact_parts:
                continue
            joined = " ; ".join(compact_parts)
            if len(joined) > _MAX_PERSONA_CHARS_PER_FILE:
                joined = joined[:_MAX_PERSONA_CHARS_PER_FILE].rstrip() + "…"
            stem = np.rel.removeprefix(f"{_PERSONA_PREFIX}/").removesuffix(".md")
            lines.append(f"{stem}: {joined}")
        return lines

    def _compile_catalog(
        self, *, max_catalog: int, include_archive: bool
    ) -> tuple[list[str], int]:
        if not self.rag_db.exists():
            return [], 0
        try:
            conn = connect(self.rag_db)
        except sqlite3.Error:
            return [], 0
        try:
            superseded = load_superseded_map(conn)
            rows = conn.execute(
                "SELECT d.path, d.content_hash, d.updated_at,"
                " COALESCE(m.note_type, '') AS note_type,"
                " COALESCE(m.status, '') AS status,"
                " COALESCE(m.tags_json, '[]') AS tags_json,"
                " COALESCE(c.title, '') AS title,"
                " COALESCE(c.heading, '') AS heading"
                " FROM documents d"
                " LEFT JOIN document_meta m ON m.path = d.path"
                " LEFT JOIN chunks c ON c.path = d.path AND c.active = 1 AND c.ordinal = 0"
                " WHERE d.active = 1"
                " ORDER BY d.updated_at DESC, d.path ASC"
            ).fetchall()
        except sqlite3.Error:
            return [], 0
        finally:
            conn.close()

        entries: list[str] = []
        seen: set[str] = set()
        for row in rows:
            rel = row["path"]
            if rel in seen or not read_allowed(rel):
                continue
            seen.add(rel)
            zone = zone_of(rel)
            if zone in (Zone.PRIVATE, Zone.GENERATED, Zone.LEXICAL_ONLY):
                continue
            if zone is Zone.ARCHIVE and not include_archive:
                continue
            if rel in superseded:
                continue
            try:
                tags = json.loads(row["tags_json"] or "[]")
                tags_csv = ",".join(str(t) for t in tags[:6]) if isinstance(tags, list) else ""
            except (json.JSONDecodeError, TypeError):
                tags_csv = ""
            title = (row["title"] or row["heading"] or Path(rel).stem).replace("|", "/")
            ntype = str(row["note_type"] or "").replace("|", "/")
            status = str(row["status"] or "").replace("|", "/")
            h16 = short_hash(str(row["content_hash"] or ""))
            entries.append(f"{rel}|{ntype}|{status}|{tags_csv}|{title}|{h16}")
        return entries[:max_catalog], len(entries)

    def _compile_review_counts(self) -> dict[str, int]:
        q = self.review.queue(limit=100, verbosity="compact")
        counts: dict[str, int] = {}
        for item in q.get("items", ()):
            kind = str(item.get("kind") or "other")
            counts[kind] = counts.get(kind, 0) + 1
        return counts
