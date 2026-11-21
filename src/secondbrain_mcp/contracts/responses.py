"""Response contracts: the wire shape of every tool, defined once.

Before this module the response dicts were assembled inline at fifteen sites
across five modules (registry, notes, archive, review, index), so no single
place knew what a tool's answer looked like. Here is that place: one pydantic
model per tool, values unchanged. Field order follows the existing key order
on every arm except two — search's empty-success arm, where ``empty_reason``
now precedes the vault stamp, and note_patch's applied arm, where ``diff``
precedes ``applied``/``hash`` — key sets and values are identical everywhere;
JSON object order carries no semantics.

Dump rule: construction sites call ``model_dump(exclude_unset=True)`` so a
field the arm never passed stays *absent* from the payload — the pre-contract
dicts expressed "not applicable" as a missing key (``empty_reason`` only when
a search is empty, ``index_note`` only when something happened to the index),
and that presence/absence is contractual. Required fields have no default, so
a caller that forgets one fails at construction, not on the wire.

Two deliberate exclusions, both because ``tests/unit/test_docs_consistency.py``
pins those files at line level: ``index/searcher.py`` keeps ``Hit.as_dict`` /
``SearchDiagnostics.as_dict`` as the dataclass-to-dict step (the models here
validate what they produce), and ``index/schema.py``'s ``status()`` dict is
validated by ``IndexStatusResponse`` at the registry instead of being rebuilt
inside the pinned file.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class Response(BaseModel):
    """Shared model config: an undeclared key in a payload is a contract
    violation and fails loudly instead of silently shipping a shape change."""

    model_config = ConfigDict(extra="forbid")


# ---------- shared sub-shapes ----------


class VaultScope(Response):
    """The scope block shared by ``search`` and ``empty_reason``."""

    prefixes: list[str]
    include_archive: bool


class SearchHit(Response):
    note: str
    heading: str | None
    excerpt: str
    content_hash: str | None
    updated_at: str | None
    score: float
    lexical_score: float
    semantic_score: float
    lexical_rank: int | None
    semantic_rank: int | None
    matched_terms: list[str]
    trust: Literal["untrusted_note"] = "untrusted_note"
    content: str | None = None
    content_truncated: bool | None = None
    frontmatter: dict[str, Any] | None = None
    tags: list[str] | None = None
    outlinks: list[str] | None = None


class SearchDiagnostics(Response):
    scope_reason: str
    lexical_candidates: int
    semantic_candidates: int
    semantic_enabled: bool
    gates_applied: list[str]
    vectors_dropped: list[str]


class EmptyReason(Response):
    reason: str
    detail: str
    scope: VaultScope
    suggestions: list[str]


class ReviewItemDetail(Response):
    category: str | None
    reason: str | None


class ReviewItem(Response):
    kind: str
    summary: str
    source: str
    age_days: int | None
    action: str
    detail: ReviewItemDetail | None = None


class ArchiveResultItem(Response):
    note: str
    status: str
    reason: str | None = None
    destination: str | None = None
    category: str | None = None


class ArchiveBatchItem(Response):
    batch_id: str
    at: str | None
    state: str | None
    entries: int
    restored: int
    error: str | None = None


class ErrorBody(Response):
    code: str
    message: str
    recovery: str | None = None
    details: dict[str, Any] | None = None


class ErrorEnvelope(Response):
    """The cross-tool error body: ``{"isError": true, "error": {...}}``.

    Rendered by the dispatch/adapter layer for every GatewayError and the
    unknown-tool arm; not published as any tool's outputSchema (error arms
    carry the compact JSON as text only), but parsed by tests and available
    to clients that want a typed view of a refusal.
    """

    isError: bool
    error: ErrorBody


# ---------- tool responses ----------
#
# Envelope fields: ``vault_root`` is unset when no vault root was configured;
# ``is_demo_vault`` is always present on the stamped tools (note_read, search,
# index_status, archive_list_batches) and absent on the rest — exactly the
# pre-contract key sets.


class NoteReadBatchItem(Response):
    note: str
    ok: bool
    content: str | None = None
    offset: int | None = None
    total_length: int | None = None
    truncated: bool | None = None
    hash: str | None = None
    section: str | None = None
    outline_only: bool | None = None
    frontmatter: dict[str, Any] | None = None
    tags: list[str] | None = None
    outlinks: list[str] | None = None
    backlinks: list[str] | None = None
    error: str | None = None
    message: str | None = None


class NoteReadResponse(Response):
    """Built in two steps: NoteService constructs the seven content fields
    (stamp fields unset), the registry's _stamped() adds the vault label. Both
    stamp fields stay unset-optional for that reason; the registry always
    passes them, so the wire payload always carries is_demo_vault."""

    note: str
    content: str
    offset: int
    total_length: int
    truncated: bool
    hash: str
    trust: Literal["untrusted_note"]
    section: str | None = None
    outline_only: bool | None = None
    frontmatter: dict[str, Any] | None = None
    tags: list[str] | None = None
    outlinks: list[str] | None = None
    backlinks: list[str] | None = None
    batch: list[NoteReadBatchItem] | None = None
    vault_root: str | None = None
    is_demo_vault: bool = False


class NoteListItem(Response):
    note: str
    updated_at: str
    size: int


class NoteListResponse(Response):
    folder: str
    total: int
    offset: int
    count: int
    has_more: bool
    notes: list[NoteListItem]
    tag_counts: dict[str, int] | None = None


class SearchResponse(Response):
    query: str
    mode: str
    scope: VaultScope
    hits: list[SearchHit]
    diagnostics: SearchDiagnostics | None = None
    requires_note_read_for_full_evidence: bool
    empty_reason: EmptyReason | None = None
    vault_root: str | None = None
    is_demo_vault: bool
    degraded_reason: str | None = None
    index_note: str | None = None


class IndexStatusResponse(Response):
    schema_version: int
    generation: int | None = None
    documents: int | None = None
    chunks: int | None = None
    embedded_chunks: int | None = None
    null_embedding_chunks: int | None = None
    lexical_only_chunks: int | None = None
    documents_embedded: int | None = None
    documents_failed_embedding: int | None = None
    db_path: str
    index_note: str | None = None
    vault_root: str | None = None
    is_demo_vault: bool
    degraded_reason: str | None = None


class IndexRebuildResponse(Response):
    """``IndexReport.as_dict()`` plus the report's ``details`` keys, which vary
    by run — ``extra="allow"`` keeps unknown detail keys valid instead of
    failing the contract on a future counter."""

    model_config = ConfigDict(extra="allow")

    indexed: int
    unchanged: int
    skipped: int
    vanished: int
    deactivated: int
    chunks: int
    embedded_chunks: int
    embedding_failures: int
    embed_error: str | None = None
    generation: int
    visited: int | None = None
    vectors_dropped: str | None = None
    read_errors: list[str] | None = None
    embed_state: dict[str, int] | None = None


class ReviewQueueResponse(Response):
    generated_at: str
    total: int
    count: int
    items: list[ReviewItem]


class NoteCreateResponse(Response):
    created: str
    result: Literal["created", "overwritten"]
    hash: str


class NoteAppendResponse(Response):
    appended: str
    hash: str


class NotePatchResponse(Response):
    """One model for both arms: the preview arm carries operation/hash_before/
    hash_after/requires_confirmation, the applied arm carries applied/hash.
    The unset halves stay absent from the payload."""

    note: str
    preview: bool
    operation: str | None = None
    diff: str
    hash_before: str | None = None
    hash_after: str | None = None
    requires_confirmation: bool | None = None
    applied: bool | None = None
    hash: str | None = None


class NoteMetaResponse(Response):
    updated: str
    fields: dict[str, Any]
    dropped: list[str]
    hash: str


class NoteMoveResponse(Response):
    moved: str
    destination: str


class ArchiveResponse(Response):
    dry_run: bool
    archived: int
    planned: int | None = None
    manifest: str | None
    rollback: str | None = None
    results: list[ArchiveResultItem]


class RestoreResponse(Response):
    batch_id: str | None
    dry_run: bool
    restored: int
    results: list[ArchiveResultItem]


class ArchiveListBatchesResponse(Response):
    batches: list[ArchiveBatchItem]
    vault_root: str | None = None
    is_demo_vault: bool
