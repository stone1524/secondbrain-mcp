"""The response-contract layer: one pydantic model per tool, re-exported flat.

The models live in ``responses.py``; import them from here
(``from ..contracts import SearchResponse``).
"""

from __future__ import annotations

from .responses import (
    ArchiveBatchItem,
    ArchiveListBatchesResponse,
    ArchiveResponse,
    ArchiveResultItem,
    EmptyReason,
    ErrorBody,
    ErrorEnvelope,
    IndexRebuildResponse,
    IndexStatusResponse,
    NoteAppendResponse,
    NoteCreateResponse,
    NoteListItem,
    NoteListResponse,
    NoteMetaResponse,
    NoteMoveResponse,
    NotePatchResponse,
    NoteReadResponse,
    Response,
    RestoreResponse,
    ReviewItem,
    ReviewItemDetail,
    ReviewQueueResponse,
    SearchDiagnostics,
    SearchHit,
    SearchResponse,
    VaultContextResponse,
    VaultScope,
)

__all__ = [
    "ArchiveBatchItem",
    "ArchiveListBatchesResponse",
    "ArchiveResponse",
    "ArchiveResultItem",
    "EmptyReason",
    "ErrorBody",
    "ErrorEnvelope",
    "IndexRebuildResponse",
    "IndexStatusResponse",
    "NoteAppendResponse",
    "NoteCreateResponse",
    "NoteListItem",
    "NoteListResponse",
    "NoteMetaResponse",
    "NoteMoveResponse",
    "NotePatchResponse",
    "NoteReadResponse",
    "Response",
    "RestoreResponse",
    "ReviewItem",
    "ReviewItemDetail",
    "ReviewQueueResponse",
    "SearchDiagnostics",
    "SearchHit",
    "SearchResponse",
    "VaultContextResponse",
    "VaultScope",
]
