"""Vault path policy — the single source of truth for every zone decision.

The production system implemented the same privacy rule four times (gateway,
RAG indexer, cleanup collector, maintenance) with divergent semantics: three
copies compared raw strings case-sensitively, so a vault whose directory was
spelled ``95_private`` silently disabled the private zone on Windows. This
module exists so that never happens again: every caller asks the same questions
and gets an answer derived from the resolved location, not from the caller's
spelling.

Layering rule: this module imports nothing from the package.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path, PurePosixPath


class VaultPathError(ValueError):
    """The provided path is not a usable relative vault path."""


class PrivateNoteError(PermissionError):
    """The operation would cross the private-zone boundary."""


class Zone(Enum):
    """Where a note sits relative to the gateway's access policy."""

    PRIVATE = "private"  # unreadable, unwritable, unindexed
    ARCHIVE = "archive"  # history: never indexed
    AUXILIARY = "auxiliary"  # indexed, but not in default results
    LEXICAL_ONLY = "lexical_only"  # indexed for keywords, never embedded
    GENERATED = "generated"  # machine-written aggregate; never retrievable
    STANDARD = "standard"


class IndexDecision(Enum):
    INDEX = "index"
    LEXICAL_ONLY = "lexical_only"
    SKIP = "skip"


# The archive directory's name is policy, not configuration. The zone rule
# below, the scope vocabulary (`archive_scope_requested`), the registry's
# archive probe, and `ArchiveService`'s on-disk location must all agree on one
# spelling; a rename would have to stay in sync in four places. The literal
# lives here — the single source — and `load_settings` refuses an
# SB_ARCHIVE_DIRNAME that does not fold to it (core.config), so a renamed
# archive directory can never silently fall outside the zone rules.
ARCHIVE_DIRNAME = "98_Archive"
# Folded comparison form: rules run against lower-cased paths, so every
# consumer compares with this key rather than the display spelling.
ARCHIVE_DIRNAME_KEY = ARCHIVE_DIRNAME.replace("\\", "/").strip("/").lower()


def _normalize(rel: str) -> str:
    return rel.replace("\\", "/").strip("/").lower()


# Order matters: first match wins. Patterns run against a lower-cased path, so
# no rule needs its own case handling.
_RULES: tuple[tuple[re.Pattern[str], Zone], ...] = (
    (re.compile(r"(?:^|/)95_private(?:/|$)"), Zone.PRIVATE),
    (re.compile(r"(?:^|/)\.obsidian(?:/|$)"), Zone.PRIVATE),
    (re.compile(rf"^{re.escape(ARCHIVE_DIRNAME_KEY)}/auto(?:/|$)"), Zone.GENERATED),
    (re.compile(rf"^{re.escape(ARCHIVE_DIRNAME_KEY)}(?:/|$)"), Zone.ARCHIVE),
    (re.compile(r"^90_agent(?:/|$)"), Zone.AUXILIARY),
    (re.compile(r"^30_resources/fileindex/auto-knowledge-index\.md$"), Zone.GENERATED),
    (re.compile(r"^40_persona/model/(?:audit|candidates)\.md$"), Zone.GENERATED),
    (re.compile(r"^30_resources/fileindex(?:/|$)"), Zone.LEXICAL_ONLY),
)


def zone_of(rel: str) -> Zone:
    """Classify a vault-relative path (forward slashes, no leading slash)."""
    normalized = _normalize(rel)
    for pattern, zone in _RULES:
        if pattern.search(normalized):
            return zone
    return Zone.STANDARD


def read_allowed(rel: str) -> bool:
    return zone_of(rel) is not Zone.PRIVATE


def write_allowed(rel: str) -> bool:
    return zone_of(rel) is not Zone.PRIVATE


def index_decision(rel: str) -> IndexDecision:
    zone = zone_of(rel)
    if zone is Zone.PRIVATE:
        return IndexDecision.SKIP
    # Archive content is history, not live knowledge: hundreds of machine-written
    # session artifacts would out-rank real notes on workflow-ish keywords. It is
    # skipped at index time, which is also why `include_archive` can only work if
    # the archive is indexed — see `archive_scope_requested` below.
    if zone is Zone.ARCHIVE:
        return IndexDecision.SKIP
    if zone is Zone.GENERATED:
        # An aggregate index repeats every other note's title, so it matches
        # almost any query and then out-ranks the note it was listing. It must
        # not be a retrievable document at all.
        return IndexDecision.SKIP
    if zone is Zone.LEXICAL_ONLY:
        return IndexDecision.LEXICAL_ONLY
    return IndexDecision.INDEX


def in_default_scope(rel: str) -> bool:
    """Everything indexed is a default answer except the archive.

    ``90_Agent`` used to sit here as AUXILIARY — indexed, but excluded from
    default results. On the live vault that was 19 of 44 documents (41% of the
    corpus), including the densest technical note in the system: the RAG pilot
    report. A rule meant to keep ops noise out of ordinary answers was hiding
    the answers. The archive is the only zone that still needs an explicit ask,
    because it is history rather than current knowledge.
    """
    return zone_of(rel) in (Zone.STANDARD, Zone.LEXICAL_ONLY, Zone.AUXILIARY)


def archive_scope_requested(prefixes: list[str] | None = None, *, include_archive: bool = False) -> bool:
    """Whether the caller asked for archived content."""
    if include_archive:
        return True
    for prefix in prefixes or []:
        if _normalize(prefix).startswith(ARCHIVE_DIRNAME_KEY):
            return True
    return False


def scope_prefixes_allows(rel: str, prefixes: list[str]) -> bool:
    """Explicit prefixes re-enable auxiliary areas; they never re-enable private.

    Prefix matching is case-insensitive for the same reason every other path
    decision is: on Windows ``90_agent`` and ``90_Agent`` are one directory, so
    a case-sensitive comparison produced a silent zero-hit query while
    ``zone_of`` folded the same string. Two casings in one system is a defect
    even when neither is wrong on its own.
    """
    if not read_allowed(rel):
        return False
    if not prefixes:
        return in_default_scope(rel)
    # Forward slashes and casefold, never `NotePath.fold`: on Windows that
    # helper applies `normcase`, which turns "/" into "\" and would make a
    # prefix comparison fail on the separator rather than the casing.
    folded_rel = _normalize(rel)
    for prefix in prefixes:
        folded = _normalize(prefix)
        if folded in ("", ".") or folded_rel == folded or folded_rel.startswith(folded + "/"):
            return True
    return False


_WIN32_RESERVED_NAMES = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)


def _has_ntfs_hazard_segment(path: str) -> bool:
    """Reject NTFS Alternate Data Streams (colon in segment) and Win32 reserved device names."""
    for segment in path.split("/"):
        if not segment or segment in (".", ".."):
            continue
        if ":" in segment:
            return True
        stem = segment.split(".", 1)[0].rstrip(" ").lower()
        if stem in _WIN32_RESERVED_NAMES:
            return True
    return False


def _has_unaddressable_segment(path: str) -> bool:
    """Whether any ``/``-separated segment ends in dots or spaces.

    Win32 strips trailing dots and spaces from every path component when a
    name is materialized. A spelling like "95_Private./x.md" therefore names
    a *different* file than the one it would create: while the prefix does
    not exist yet, resolve() has nothing to canonicalize against, the zone
    rules below see "95_private." (not "95_private") and classify STANDARD,
    and the eventual write lands in the real private directory the moment
    Windows drops the dot. Such components are unaddressable on the primary
    platform, so both the parser and the manifest check refuse the spelling
    outright instead of trying to guess which file it would end up being.
    (POSIX could carry a literal "dir." name; the ambiguity is exactly why it
    must not travel through here.)

    A segment that is *entirely* dots — "." or ".." — is not a name with
    trailing dots but a root/traversal spelling; it is decided by the
    resolve()+relative_to containment check, not here, so the fallback arms
    stay reachable without a symlink. ("..." is still refused: Win32 cannot
    materialize it either.)
    """
    return any(
        segment not in (".", "..") and segment != segment.rstrip(". ")
        for segment in path.split("/")
    )


@lru_cache(maxsize=16)
def _resolved_root(root: str) -> Path:
    """Resolve a vault root, memoized by its string spelling.

    ``NotePath.from_disk`` resolved the root for *every* discovered file. On a
    4.8k-note Windows vault ``pathlib`` ``resolve()`` was 70% of ``note_list``'s
    wall time, and all of it re-canonicalized the same unchanged root. The
    cache is keyed on the caller's spelling and bounded (16 entries) so a
    process that touches a handful of vaults caches all of them and one that
    churns paths cannot grow it without limit.

    Only the *root* is cached. The per-file ``resolve()`` in
    ``from_resolved_root`` stays: it is the symlink/junction escape check, and
    caching it would make containment depend on when a file was first seen.
    """
    return Path(root).resolve()


@dataclass(frozen=True, slots=True)
class NotePath:
    """A validated, vault-relative note location.

    Construction is the only place containment is decided. ``rel`` preserves the
    caller's spelling for display and for use as a database key; ``key`` is the
    case-folded form used for every comparison, so Windows casing differences can
    never produce a second identity for one file.
    """

    root: Path
    rel: str
    key: str
    absolute: Path

    @classmethod
    def parse(cls, root: Path | str, raw: str) -> NotePath:
        if not isinstance(raw, str) or not raw.strip():
            raise VaultPathError("A relative vault path is required")
        if Path(raw).is_absolute() or Path(raw).root:
            raise VaultPathError("A relative vault path is required")
        # Reject Windows drive-relative forms ("C:foo") that is_absolute misses.
        if len(raw) > 1 and raw[1] == ":":
            raise VaultPathError("A relative vault path is required")

        if _has_unaddressable_segment(raw.replace("\\", "/")):
            raise VaultPathError(
                "Path segments ending in dots or spaces are not addressable"
            )
        if _has_ntfs_hazard_segment(raw.replace("\\", "/")):
            raise VaultPathError(
                "Path contains NTFS alternate data stream syntax or reserved Win32 device name"
            )

        root_path = Path(root).resolve()
        candidate = (root_path / raw).resolve()
        return cls._from_resolved(root_path, candidate)

    @classmethod
    def _from_resolved(cls, root_path: Path, candidate: Path) -> NotePath:
        """Shared tail of parse() and from_disk(): both arguments resolved."""
        try:
            relative = candidate.relative_to(root_path)
        except ValueError as error:
            raise VaultPathError("Path escapes the vault") from error
        if str(relative) in (".", ""):
            raise VaultPathError("A note path is required, not the vault root")

        rel = relative.as_posix()
        if _has_unaddressable_segment(rel):
            raise VaultPathError(
                "Path segments ending in dots or spaces are not addressable"
            )
        if _has_ntfs_hazard_segment(rel):
            raise VaultPathError(
                "Path contains NTFS alternate data stream syntax or reserved Win32 device name"
            )
        return cls(root=root_path, rel=rel, key=cls.fold(rel), absolute=candidate)

    @staticmethod
    def fold(value: str) -> str:
        """Comparison key: separators normalized, case folded."""
        return os.path.normcase(value.replace("\\", "/")).casefold()

    @property
    def zone(self) -> Zone:
        return zone_of(self.key)

    def assert_readable(self) -> NotePath:
        if not read_allowed(self.key):
            raise PrivateNoteError("Private notes are not readable through this gateway")
        return self

    def assert_writable(self) -> NotePath:
        if not write_allowed(self.key):
            raise PrivateNoteError("Cannot write into a private area through this gateway")
        return self

    @classmethod
    def from_disk(cls, root: Path | str, file: Path | str) -> NotePath:
        """Build from a path discovered on disk; already known to be inside.

        The root resolve is memoized (see ``_resolved_root``): a scan calls this
        once per file with the same root, and re-canonicalizing an unchanged
        root per file dominated ``note_list`` on a real vault. Containment is
        unchanged — ``from_resolved_root`` still resolves the file itself.
        """
        return cls.from_resolved_root(_resolved_root(str(root)), file)

    @classmethod
    def from_resolved_root(cls, root_path: Path, file: Path | str) -> NotePath:
        """from_disk() for a caller already holding ``Path(root).resolve()``.

        The indexer's scan loop resolves the vault root once at construction
        and walks it; re-resolving the same root for every note was 10k wasted
        syscalls on Windows — together with the parse()-side duplicate of the
        same chain, four resolves per note, about a third of a 37s warm scan.
        Containment is still decided here, by ``relative_to`` against the
        given root, and the per-file ``resolve()`` keeps symlink escapes on
        the same code path as parse(): a cost refactor, not a second policy.
        """
        path = Path(file)
        if not path.is_absolute():
            path = root_path / path
        return cls._from_resolved(root_path, path.resolve())

    @staticmethod
    def is_manifest_safe(value: object) -> bool:
        """Manifest entries are untrusted: only vault-relative, non-traversing."""
        if not isinstance(value, str) or not value.strip():
            return False
        normalized = value.replace("\\", "/")
        if normalized.startswith("/"):
            return False
        if Path(value).is_absolute() or Path(value).root:
            return False
        if len(value) > 1 and value[1] == ":":
            return False
        # Same Win32 trailing-dot/space hazard as NotePath.parse — see
        # _has_unaddressable_segment for why both sides must refuse it.
        if _has_unaddressable_segment(normalized):
            return False
        if _has_ntfs_hazard_segment(normalized):
            return False
        # Pure-dot segments pass that guard by design; "." folds to an empty
        # parts tuple and names the vault root, which is still not a note.
        parts = PurePosixPath(normalized).parts
        return bool(parts) and ".." not in parts
