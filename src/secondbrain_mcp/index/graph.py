"""Note metadata, tag, wikilink, and section extraction for AI retrieval & graph queries.

All functions in this module are pure or read-only helpers:
* ``parse_frontmatter`` parses YAML frontmatter scalars, inline lists, and multiline lists.
* ``extract_tags`` merges frontmatter ``tags`` and body ``#tag`` tokens (excluding fenced/inline code, headings, URLs, and pure-numeric fragments).
* ``extract_wikilinks`` parses ``[[target|alias#heading]]`` note links (excluding code blocks, image embeds ``![[...]]``, and same-note ``[[#anchor]]`` links).
* ``extract_section`` slices a note body by heading (including its subsections) so AI callers can read one section without paying tokens for a 50k-char note.
* ``link_matches_target`` resolves whether an outlink targets a given vault-relative note path (full path or Obsidian short stem, case-insensitive).
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from ..core.policy import read_allowed
from .text import split_frontmatter

# Dirty-marker file names, owned here so every layer (registry probes, service
# fast paths) spells them from one source.
DIRTY_MARKER_NAME = "index-dirty"
DIRTY_PATHS_DIR_NAME = "index-dirty-paths"

_FENCED_CODE = re.compile(r"(?:```[\s\S]*?```|~~~[\s\S]*?~~~)")
_INLINE_CODE = re.compile(r"`[^`\n]+`")
_URL_PATTERN = re.compile(r"https?://[^\s)\]>\"']+")
_HEADING_LINE = re.compile(r"^#{1,6}\s+.*$", re.MULTILINE)
_BODY_TAG = re.compile(
    r"(?:^|(?<=[\s(\[，。；：、\"']))#([A-Za-z0-9_\u3400-\u9fff][A-Za-z0-9_\u3400-\u9fff/-]*)"
)
_WIKILINK = re.compile(r"(?<!!)\[\[([^\[\]\n]+)\]\]")
_KEY_VALUE = re.compile(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$")
_LIST_ITEM = re.compile(r"^\s*-\s+(.+)$")
_IMAGE_EXTS = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".bmp", ".pdf", ".mp3", ".mp4"}
)


def _strip_quotes(raw: str) -> str:
    text = raw.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        return text[1:-1].strip()
    return text


def _parse_scalar(raw: str) -> Any:
    text = raw.strip()
    if not text:
        return ""
    if (
        len(text) >= 2
        and text[0] == text[-1]
        and text[0] in ('"', "'")
    ):
        return text[1:-1]
    lower = text.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in ("null", "~"):
        return None
    if re.fullmatch(r"-?\d+", text):
        try:
            return int(text)
        except ValueError:
            return text
    if re.fullmatch(r"-?\d+\.\d+", text):
        try:
            return float(text)
        except ValueError:
            return text
    return text


def _parse_inline_list(raw: str) -> list[str]:
    inner = raw.strip()[1:-1].strip()
    if not inner:
        return []
    items: list[str] = []
    for part in inner.split(","):
        cleaned = _strip_quotes(part)
        if cleaned:
            items.append(cleaned)
    return items


def parse_frontmatter(content: str) -> dict[str, Any]:
    """Safely parse YAML frontmatter into a dictionary without external YAML deps."""
    front, _ = split_frontmatter(content)
    if not front.strip():
        return {}
    result: dict[str, Any] = {}
    current_list_key: str | None = None
    for line in front.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        list_match = _LIST_ITEM.match(line)
        if list_match and current_list_key is not None:
            item = _strip_quotes(list_match.group(1))
            if item:
                existing = result.get(current_list_key)
                if isinstance(existing, list):
                    existing.append(item)
            continue
        kv_match = _KEY_VALUE.match(line)
        if not kv_match:
            current_list_key = None
            continue
        key = kv_match.group(1).strip()
        raw_val = kv_match.group(2).strip()
        if not raw_val:
            result[key] = []
            current_list_key = key
        elif raw_val.startswith("[") and raw_val.endswith("]"):
            result[key] = _parse_inline_list(raw_val)
            current_list_key = None
        else:
            result[key] = _parse_scalar(raw_val)
            current_list_key = None
    return result


def _strip_code_and_urls(body: str) -> str:
    cleaned = _FENCED_CODE.sub(" ", body)
    cleaned = _INLINE_CODE.sub(" ", cleaned)
    cleaned = _URL_PATTERN.sub(" ", cleaned)
    return cleaned


def _normalize_tag(raw: str) -> str | None:
    tag = _strip_quotes(str(raw)).lstrip("#").strip().strip("/").lower()
    if not tag:
        return None
    # Pure numbers (#123) or punctuation-only strings are not tags
    if not re.search(r"[a-z\u3400-\u9fff]", tag):
        return None
    return tag


def extract_tags(content: str) -> list[str]:
    """Return sorted unique lower-case tags from frontmatter and note body."""
    fm = parse_frontmatter(content)
    tags: set[str] = set()
    raw_fm_tags = fm.get("tags")
    if isinstance(raw_fm_tags, list):
        for item in raw_fm_tags:
            norm = _normalize_tag(str(item))
            if norm:
                tags.add(norm)
    elif isinstance(raw_fm_tags, str) and raw_fm_tags.strip():
        for part in re.split(r"[,\s]+", raw_fm_tags):
            norm = _normalize_tag(part)
            if norm:
                tags.add(norm)

    _, body = split_frontmatter(content)
    scrubbed = _strip_code_and_urls(body)
    scrubbed = _HEADING_LINE.sub(" ", scrubbed)
    for match in _BODY_TAG.finditer(scrubbed):
        norm = _normalize_tag(match.group(1))
        if norm:
            tags.add(norm)
    return sorted(tags)


def _normalize_wikilink_target(raw: str) -> str | None:
    target = raw.split("|", 1)[0].split("#", 1)[0].strip()
    if not target:
        return None
    target = target.replace("\\", "/").strip("/")
    if not target:
        return None
    lower = target.lower()
    if any(lower.endswith(ext) for ext in _IMAGE_EXTS):
        return None
    if lower.endswith(".md"):
        target = target[:-3]
    return target.strip() or None


def extract_wikilinks(content: str) -> list[str]:
    """Return deduplicated note outlinks (in appearance order) from ``[[...]]``."""
    _, body = split_frontmatter(content)
    scrubbed = _FENCED_CODE.sub(" ", body)
    scrubbed = _INLINE_CODE.sub(" ", scrubbed)
    seen: set[str] = set()
    links: list[str] = []
    for match in _WIKILINK.finditer(scrubbed):
        target = _normalize_wikilink_target(match.group(1))
        if target and target not in seen:
            seen.add(target)
            links.append(target)
    return links


def _strip_md_suffix(path: str) -> str:
    norm = path.replace("\\", "/").strip("/").lower()
    return norm.removesuffix(".md")


def link_matches_target(outlink: str, target_rel: str) -> bool:
    """Whether ``outlink`` points to ``target_rel`` (by relative path or file stem)."""
    link_norm = _strip_md_suffix(outlink)
    if not link_norm:
        return False
    target_norm = _strip_md_suffix(target_rel)
    if link_norm == target_norm:
        return True
    if "/" not in link_norm:
        target_stem = target_norm.rsplit("/", 1)[-1]
        return link_norm == target_stem
    return False


def extract_section(content: str, heading: str) -> tuple[str, str] | None:
    """Extract a markdown section (including its subsections) by heading text.

    Returns ``(matched_heading_title, section_markdown)`` or ``None`` if no
    heading matches. Supports exact case-insensitive match first, falling back
    to substring match if unique.
    """
    target = heading.lstrip("#").strip().lower()
    if not target:
        return None
    _, body = split_frontmatter(content)
    lines = body.splitlines()
    headings: list[tuple[int, int, str]] = []  # (line_index, level, title)
    for idx, line in enumerate(lines):
        m = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if m:
            headings.append((idx, len(m.group(1)), m.group(2).strip()))

    chosen: tuple[int, int, str] | None = None
    for item in headings:
        if item[2].lower() == target:
            chosen = item
            break
    if chosen is None:
        sub_matches = [item for item in headings if target in item[2].lower()]
        if len(sub_matches) == 1:
            chosen = sub_matches[0]
    if chosen is None:
        return None

    start_idx, level, matched_title = chosen
    end_idx = len(lines)
    for idx, h_level, _ in headings:
        if idx > start_idx and h_level <= level:
            end_idx = idx
            break
    section_text = "\n".join(lines[start_idx:end_idx]).strip()
    return matched_title, section_text


def extract_outline(content: str) -> str:
    """The heading tree with each section's prose char count, one line per
    heading: ``## 阶段门 (chars: 1420)`` — the ~50-token probe an AI reads
    before deciding which ``section`` to slice. A section spans until the next
    heading of the same or higher level, so subsection lines (their titles
    included) count into their parent."""
    _, body = split_frontmatter(content)
    lines = body.splitlines()
    headings: list[tuple[int, int, str]] = []  # (line_index, level, title)
    for idx, line in enumerate(lines):
        match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if match:
            headings.append((idx, len(match.group(1)), match.group(2).strip()))
    if not headings:
        return ""
    outline: list[str] = []
    for position, (idx, level, title) in enumerate(headings):
        end = len(lines)
        for next_idx, next_level, _ in headings[position + 1 :]:
            if next_level <= level:
                end = next_idx
                break
        section = " ".join(" ".join(lines[idx + 1 : end]).split())
        outline.append(f"{'#' * level} {title} (chars: {len(section)})")
    return "\n".join(outline)


def _normalize_relation_targets(raw: Any) -> list[str]:
    """Extract normalized link targets from frontmatter list/scalar fields
    such as ``supersedes`` or ``relates_to``."""
    if raw is None:
        return []
    items = raw if isinstance(raw, list) else [raw]
    seen: set[str] = set()
    targets: list[str] = []
    for item in items:
        text = str(item or "").strip()
        if not text:
            continue
        if text.startswith("[[") and text.endswith("]]"):
            text = text[2:-2].strip()
        norm = _normalize_wikilink_target(text)
        if norm and norm.lower() not in seen:
            seen.add(norm.lower())
            targets.append(norm)
    return targets


def _stem_key(target: str) -> str:
    return _strip_md_suffix(target).rsplit("/", 1)[-1].lower()


def extract_edges(src_rel: str, content: str) -> list[tuple[str, str, str, str]]:
    """Extract normalized ``(src, dst, dst_key, rel)`` graph edges from a note:
    body ``[[wikilinks]]`` (``wikilink``) plus frontmatter ``supersedes`` and
    ``relates_to``."""
    fm = parse_frontmatter(content)
    rows: list[tuple[str, str, str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(dst: str, rel: str) -> None:
        key = (dst.lower(), rel)
        if key in seen:
            return
        seen.add(key)
        rows.append((src_rel, dst, _stem_key(dst), rel))

    for target in extract_wikilinks(content):
        add(target, "wikilink")
    for target in _normalize_relation_targets(fm.get("supersedes")):
        add(target, "supersedes")
    for target in _normalize_relation_targets(fm.get("relates_to")):
        add(target, "relates_to")
    return rows


def load_superseded_map(connection: sqlite3.Connection) -> dict[str, list[str]]:
    """Return ``{superseded_path: [superseding_paths...]}`` for active readable
    notes marked ``status: superseded|expired`` or targeted by an active
    ``supersedes`` edge. Private sources are strictly excluded."""
    try:
        active_rows = connection.execute(
            "SELECT d.path, COALESCE(m.status, '') AS status"
            " FROM documents d LEFT JOIN document_meta m ON m.path = d.path"
            " WHERE d.active = 1"
        ).fetchall()
    except sqlite3.Error:
        return {}
    by_stem: dict[str, list[str]] = {}
    superseded: dict[str, set[str]] = {}
    for row in active_rows:
        rel = row["path"]
        if not read_allowed(rel):
            continue
        by_stem.setdefault(_stem_key(rel), []).append(rel)
        if str(row["status"] or "").strip().lower() in ("superseded", "expired"):
            superseded.setdefault(rel, set())

    has_edges = (
        connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='edges'"
        ).fetchone()
        is not None
    )
    if has_edges:
        try:
            edge_rows = connection.execute(
                "SELECT e.src, e.dst, e.dst_key FROM edges e"
                " JOIN documents d ON d.path = e.src AND d.active = 1"
                " WHERE e.rel = 'supersedes'"
            ).fetchall()
        except sqlite3.Error:
            edge_rows = []
        for edge in edge_rows:
            src = edge["src"]
            if not read_allowed(src):
                continue
            dst = str(edge["dst"] or "")
            dst_key = str(edge["dst_key"] or "").lower()
            for candidate in by_stem.get(dst_key, ()):
                if candidate != src and link_matches_target(dst, candidate):
                    superseded.setdefault(candidate, set()).add(src)
    return {path: sorted(sources) for path, sources in superseded.items()}


def encode_document_meta(content: str) -> tuple[str, str, str, str, str]:
    """Return ``(status, note_type, tags_json, outlinks_json, frontmatter_json)``."""
    fm = parse_frontmatter(content)
    status = str(fm.get("status") or "").strip().lower()
    note_type = str(fm.get("type") or "").strip().lower()
    tags = extract_tags(content)
    outlinks = extract_wikilinks(content)
    return (
        status,
        note_type,
        json.dumps(tags, ensure_ascii=False),
        json.dumps(outlinks, ensure_ascii=False),
        json.dumps(fm, ensure_ascii=False),
    )


def load_tags_map(
    rag_db: Path | None, *, folder_prefix: str | None = None
) -> dict[str, list[str]] | None:
    """Per-note parsed tags from ``document_meta``, or ``None`` when the fast
    path is unavailable (missing database, a pending dirty marker, or an
    unreadable file) — the caller then falls back to reading each note.

    ``folder_prefix`` scopes the SQL read to that subtree, so note_list with a
    folder no longer parses every document's tags. The prefix is folded and
    %-escaped: LIKE wildcards in a folder name must match literally, or
    "web_old" would match a sibling "webXold". A prefix SQLite's ASCII-only
    lower() cannot fold (non-ASCII-cased folder names) matches no rows and
    the caller falls back to disk — graceful, never wrong."""
    from .schema import connect

    if rag_db is None or not Path(rag_db).exists():
        return None
    rag_db = Path(rag_db)
    if (rag_db.parent / DIRTY_MARKER_NAME).exists():
        return None
    if (rag_db.parent / DIRTY_PATHS_DIR_NAME).exists():
        return None
    try:
        connection = connect(rag_db)
    except sqlite3.Error:
        return None
    try:
        clean_prefix = (folder_prefix or "").replace("\\", "/").strip("/").lower()
        if clean_prefix:
            escaped = (
                clean_prefix.replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            rows = connection.execute(
                "SELECT path, tags_json FROM document_meta"
                " WHERE lower(path) LIKE ? ESCAPE '\\'",
                (escaped + "/%",),
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT path, tags_json FROM document_meta"
            ).fetchall()
    except sqlite3.Error:
        return None
    finally:
        connection.close()
    mapping: dict[str, list[str]] = {}
    for row in rows:
        # Defense in depth, same posture as load_active_meta_rows: the private
        # zone must not surface through a tags mapping even for rows some
        # non-gateway writer seeded.
        if not read_allowed(row["path"]):
            continue
        try:
            tags = json.loads(row["tags_json"] or "[]")
        except (json.JSONDecodeError, TypeError):
            tags = []
        mapping[row["path"]] = tags if isinstance(tags, list) else []
    return mapping


def _date_matches(
    note_updated: str,
    *,
    updated_after: str | None = None,
    updated_before: str | None = None,
) -> bool:
    if not note_updated:
        return False
    stamp = str(note_updated).strip()
    if updated_after:
        after = updated_after.strip()
        compare_val = stamp[: len(after)] if len(after) == 10 else stamp
        if compare_val < after:
            return False
    if updated_before:
        before = updated_before.strip()
        compare_val = stamp[: len(before)] if len(before) == 10 else stamp
        if compare_val > before:
            return False
    return True


def _json_list(raw: str | None) -> list:
    try:
        value = json.loads(raw or "[]")
    except (json.JSONDecodeError, TypeError):
        return []
    return value if isinstance(value, list) else []


def load_active_meta_rows(connection: sqlite3.Connection) -> list[tuple]:
    """Parsed metadata tuples ``(path, updated_at, status, note_type, tags,
    outlinks, frontmatter)`` for every active document. Private rows are
    refused here, once, rather than per query — the single row source for
    structured/backlink filters, cached per index state by the Searcher."""
    rows: list[tuple] = []
    for row in connection.execute(
        "SELECT d.path, d.updated_at AS doc_updated_at, m.status, m.note_type,"
        " m.tags_json, m.outlinks_json, m.frontmatter_json"
        " FROM documents d LEFT JOIN document_meta m ON m.path = d.path"
        " WHERE d.active = 1"
    ).fetchall():
        if not read_allowed(row["path"]):
            continue
        try:
            fm = json.loads(row["frontmatter_json"] or "{}")
            if not isinstance(fm, dict):
                fm = {}
        except (json.JSONDecodeError, TypeError):
            fm = {}
        rows.append(
            (
                row["path"],
                str(row["doc_updated_at"] or ""),
                str(row["status"] or "").lower(),
                str(row["note_type"] or "").lower(),
                _json_list(row["tags_json"]),
                _json_list(row["outlinks_json"]),
                fm,
            )
        )
    return rows


def filter_metadata_rows(
    rows: list[tuple],
    *,
    tags: list[str] | tuple[str, ...] | None = None,
    status: str | None = None,
    note_type: str | None = None,
    updated_after: str | None = None,
    updated_before: str | None = None,
    links_to: str | None = None,
) -> set[str] | None:
    """Paths matching every supplied filter over preloaded metadata rows, or
    ``None`` when no filter was requested. Row shape per
    :func:`load_active_meta_rows`."""
    req_tags = [
        norm
        for item in (tags or ())
        if (norm := _normalize_tag(str(item))) is not None
    ]
    req_status = status.strip().lower() if status and status.strip() else None
    req_type = note_type.strip().lower() if note_type and note_type.strip() else None
    req_after = updated_after.strip() if updated_after and updated_after.strip() else None
    req_before = updated_before.strip() if updated_before and updated_before.strip() else None
    req_link = links_to.strip() if links_to and links_to.strip() else None

    if not any((req_tags, req_status, req_type, req_after, req_before, req_link)):
        return None

    matched: set[str] = set()
    for path, doc_updated, row_status, row_type, row_tags, row_outlinks, fm in rows:
        if req_status is not None and row_status != req_status:
            continue
        if req_type is not None and row_type != req_type:
            continue
        if req_tags and not all(tag in row_tags for tag in req_tags):
            continue
        if req_link is not None and not any(
            link_matches_target(str(link), req_link) for link in row_outlinks
        ):
            continue
        if req_after is not None or req_before is not None:
            fm_updated = str(fm.get("updated_at") or "")
            effective_date = fm_updated or doc_updated
            if not _date_matches(
                effective_date,
                updated_after=req_after,
                updated_before=req_before,
            ):
                continue
        matched.add(path)
    return matched


def matching_metadata_paths(
    connection: sqlite3.Connection,
    *,
    tags: list[str] | tuple[str, ...] | None = None,
    status: str | None = None,
    note_type: str | None = None,
    updated_after: str | None = None,
    updated_before: str | None = None,
    links_to: str | None = None,
) -> set[str] | None:
    """Uncached entry: filter over one fresh metadata row load."""
    return filter_metadata_rows(
        load_active_meta_rows(connection),
        tags=tags,
        status=status,
        note_type=note_type,
        updated_after=updated_after,
        updated_before=updated_before,
        links_to=links_to,
    )


def filter_only_entries(
    connection: sqlite3.Connection,
    matched_paths: set[str],
    allowed_fn,
    limit: int,
) -> list[dict]:
    """Build ranked entry dicts for filter-only queries (query.text == '')."""
    eligible = [p for p in matched_paths if read_allowed(p) and allowed_fn(p)]
    if not eligible:
        return []
    placeholders = ",".join("?" for _ in eligible)
    doc_rows = {
        row["path"]: row
        for row in connection.execute(
            "SELECT d.path, d.content_hash, d.updated_at, m.frontmatter_json"
            f" FROM documents d LEFT JOIN document_meta m ON m.path = d.path"
            f" WHERE d.active = 1 AND d.path IN ({placeholders})",
            tuple(eligible),
        ).fetchall()
    }
    chunk_rows = {}
    for row in connection.execute(
        "SELECT path, heading, content FROM chunks"
        f" WHERE active = 1 AND ordinal = 0 AND path IN ({placeholders})",
        tuple(eligible),
    ).fetchall():
        chunk_rows.setdefault(row["path"], row)

    items: list[tuple[str, str, dict]] = []
    for path in eligible:
        doc = doc_rows.get(path)
        if doc is None:
            continue
        chunk = chunk_rows.get(path)
        sort_date = str(doc["updated_at"] or "")
        try:
            fm = json.loads(doc["frontmatter_json"] or "{}")
            if isinstance(fm, dict) and fm.get("updated_at"):
                sort_date = str(fm["updated_at"])
        except (json.JSONDecodeError, TypeError):
            pass
        items.append(
            (
                sort_date,
                path,
                {
                    "note": path,
                    "heading": (chunk["heading"] or None) if chunk else None,
                    "excerpt": (chunk["content"][:900]) if chunk else "",
                    "content_hash": doc["content_hash"],
                    "updated_at": doc["updated_at"],
                },
            )
        )
    items.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in items[: max(1, min(limit, 50))]]


def load_note_graph_meta(
    connection: sqlite3.Connection,
    note_rel: str,
    content: str,
) -> tuple[dict[str, Any], list[str], list[str], list[str]]:
    """Return ``(frontmatter, tags, outlinks, backlinks)`` for ``note_rel``."""
    fm = parse_frontmatter(content)
    tags = extract_tags(content)
    outlinks = extract_wikilinks(content)
    backlinks: list[str] = []
    # A backlink's outlink must contain the target's stem: link_matches_target
    # accepts a full-path or bare-stem form, both ending in the stem, so the
    # lowered JSON is a necessary-condition filter. The lowering is Python's
    # str.lower (Unicode-correct) — SQLite's lower() folds ASCII only and
    # would have silently dropped non-ASCII-cased outlinks. The skip runs
    # before json.loads, so an include_links read on a large vault parses the
    # candidate rows, not every document's outlinks.
    target_stem = _strip_md_suffix(note_rel).rsplit("/", 1)[-1]
    try:
        has_edges = (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='edges'"
            ).fetchone()
            is not None
        )
        if has_edges and target_stem:
            # O(1) indexed backlink lookup via edges(dst_key, rel).
            edge_rows = connection.execute(
                "SELECT DISTINCT e.src, e.dst FROM edges e"
                " JOIN documents d ON d.path = e.src AND d.active = 1"
                " WHERE e.dst_key = ? AND e.rel IN ('wikilink', 'relates_to')",
                (target_stem.lower(),),
            ).fetchall()
            seen_src: set[str] = set()
            for row in edge_rows:
                source_path = row["src"]
                if (
                    source_path == note_rel
                    or source_path in seen_src
                    or not read_allowed(source_path)
                ):
                    continue
                if link_matches_target(str(row["dst"]), note_rel):
                    seen_src.add(source_path)
                    backlinks.append(source_path)
        else:
            rows = connection.execute(
                "SELECT d.path, m.outlinks_json FROM documents d"
                " JOIN document_meta m ON m.path = d.path"
                " WHERE d.active = 1"
            ).fetchall()
            for row in rows:
                source_path = row["path"]
                if source_path == note_rel or not read_allowed(source_path):
                    continue
                if target_stem and target_stem not in str(
                    row["outlinks_json"] or ""
                ).lower():
                    continue
                try:
                    links = json.loads(row["outlinks_json"] or "[]")
                except (json.JSONDecodeError, TypeError):
                    continue
                if any(link_matches_target(str(link), note_rel) for link in links):
                    backlinks.append(source_path)
    except sqlite3.Error:
        pass
    backlinks.sort()
    return fm, tags, outlinks, backlinks


def resolve_note_links_from_vault(
    vault_root: Path,
    note_rel: str,
    content: str,
    *,
    rag_db: Path | None = None,
) -> tuple[dict[str, Any], list[str], list[str], list[str]]:
    """Compute ``(frontmatter, tags, outlinks, backlinks)`` using the SQLite
    ``document_meta`` fast path when the index is clean, falling back to a vault
    scan otherwise. Strictly excludes ``95_Private`` and ``.obsidian``."""
    import os

    from ..core.policy import NotePath, VaultPathError
    from .schema import connect

    if (
        rag_db is not None
        and rag_db.exists()
        and not (rag_db.parent / DIRTY_MARKER_NAME).exists()
        and not (rag_db.parent / DIRTY_PATHS_DIR_NAME).exists()
    ):
        try:
            conn = connect(rag_db)
            try:
                has_rows = conn.execute(
                    "SELECT 1 FROM document_meta LIMIT 1"
                ).fetchone()
                if has_rows is not None:
                    return load_note_graph_meta(conn, note_rel, content)
            finally:
                conn.close()
        except sqlite3.Error:
            # Fall back to disk walk when the index database is unavailable
            pass

    fm = parse_frontmatter(content)
    tags = extract_tags(content)
    outlinks = extract_wikilinks(content)
    backlinks: list[str] = []
    resolved_root = vault_root.resolve()
    for directory, dirnames, filenames in os.walk(resolved_root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for name in filenames:
            if not name.lower().endswith(".md"):
                continue
            file = Path(directory) / name
            try:
                np = NotePath.from_resolved_root(resolved_root, file)
            except (VaultPathError, ValueError):
                continue
            if not read_allowed(np.key) or np.rel == note_rel:
                continue
            try:
                other_text = file.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            other_links = extract_wikilinks(other_text)
            if any(link_matches_target(link, note_rel) for link in other_links):
                backlinks.append(np.rel)
    backlinks.sort()
    return fm, tags, outlinks, backlinks


