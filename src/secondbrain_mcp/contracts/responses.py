"""Response contracts: the wire shape of every tool, defined once.

AI-first compact defaults: callers receive minimal machine payloads by default
(``verbosity="compact"``) and can opt into ``verbosity="full"`` for diagnostic
envelopes. Every conditional field is default-unset optional and serialized via
``model_dump(exclude_unset=True)``, while ``extra="forbid"`` catches contract
drift loudly.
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
    score: float
    heading: str | None = None
    excerpt: str | None = None
    content_hash: str | None = None
    updated_at: str | None = None
    lexical_score: float | None = None
    semantic_score: float | None = None
    lexical_rank: int | None = None
    semantic_rank: int | None = None
    matched_terms: list[str] | None = None
    trust: Literal["untrusted_note"] | None = None
    section: str | None = None
    content: str | None = None
    content_truncated: bool | None = None
    frontmatter: dict[str, Any] | None = None
    tags: list[str] | None = None
    outlinks: list[str] | None = None
    supersedes: list[str] | None = None
    superseded_by: list[str] | None = None


class SearchDiagnostics(Response):
    scope_reason: str
    lexical_candidates: int
    semantic_candidates: int
    semantic_enabled: bool
    gates_applied: list[str]
    vectors_dropped: list[str]


class EmptyReason(Response):
    reason: str
    archive_excluded: bool | None = None
    semantic: bool | None = None
    filters: dict[str, Any] | None = None
    detail: str | None = None
    scope: VaultScope | None = None
    suggestions: list[str] | None = None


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
    """The cross-tool error body: ``{"isError": true, "error": {...}}``."""

    isError: bool
    error: ErrorBody


# ---------- tool responses ----------


class NoteReadBatchItem(Response):
    note: str
    ok: bool
    content: str | None = None
    unchanged: bool | None = None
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
    note: str
    hash: str
    trust: Literal["untrusted_note"]
    content: str | None = None
    unchanged: bool | None = None
    offset: int | None = None
    total_length: int | None = None
    truncated: bool | None = None
    section: str | None = None
    outline_only: bool | None = None
    frontmatter: dict[str, Any] | None = None
    tags: list[str] | None = None
    outlinks: list[str] | None = None
    backlinks: list[str] | None = None
    batch: list[NoteReadBatchItem] | None = None
    vault_root: str | None = None
    is_demo_vault: bool | None = None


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
    hits: list[SearchHit]
    trust: Literal["untrusted_note"] = "untrusted_note"
    query: str | None = None
    mode: str | None = None
    scope: VaultScope | None = None
    diagnostics: SearchDiagnostics | None = None
    requires_note_read_for_full_evidence: bool | None = None
    empty_reason: EmptyReason | None = None
    vault_root: str | None = None
    is_demo_vault: bool | None = None
    degraded_reason: str | None = None
    index_note: str | None = None


class IndexStatusResponse(Response):
    schema_version: int
    db_path: str
    generation: int | None = None
    documents: int | None = None
    chunks: int | None = None
    embedded_chunks: int | None = None
    null_embedding_chunks: int | None = None
    lexical_only_chunks: int | None = None
    documents_embedded: int | None = None
    documents_failed_embedding: int | None = None
    index_note: str | None = None
    vault_root: str | None = None
    is_demo_vault: bool | None = None
    degraded_reason: str | None = None


class IndexRebuildResponse(Response):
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
    note: str
    preview: bool
    operation: str | None = None
    diff: str | None = None
    ops: int | None = None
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
    is_demo_vault: bool | None = None


class VaultContextResponse(Response):
    etag: str
    trust: Literal["untrusted_note"] = "untrusted_note"
    unchanged: bool | None = None
    persona: list[str] | None = None
    catalog: list[str] | None = None
    catalog_total: int | None = None
    review_counts: dict[str, int] | None = None
    is_demo_vault: bool | None = None
