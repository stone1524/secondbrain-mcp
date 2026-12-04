"""Compact content hashing for optimistic concurrency.

SQLite rows and archive rollback manifests store full 64-hex SHA-256 digests;
wire payloads return 16-hex (64-bit) prefixes to cut LLM token overhead and
transcription errors while accepting either 16-hex or full 64-hex on writes.
"""

from __future__ import annotations

import hashlib

SHORT_HASH_LEN = 16


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def short_hash(full_hex: str) -> str:
    return full_hex[:SHORT_HASH_LEN]


def hash_matches(actual_full_hex: str, expected: str | None) -> bool:
    if not expected or not isinstance(expected, str):
        return False
    cand = expected.strip().lower()
    actual = actual_full_hex.lower()
    if cand == actual:
        return True
    return len(cand) == SHORT_HASH_LEN and actual.startswith(cand)
