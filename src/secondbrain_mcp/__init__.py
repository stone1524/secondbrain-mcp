"""secondbrain-mcp: safety-first building blocks for agent-writable knowledge bases.

This facade deliberately re-exports nothing. It used to re-export the v1
module classes (``Archiver``, ``AuditLog``, ``FileLock``, ``VaultPaths``), but
v2 judged several of those implementations defective and rewrote them — the v1
``Archiver`` moved files before writing the rollback manifest, the v1
``FileLock`` had no ownership token and could retire the next holder's lock,
and the v1 ``AuditLog`` wrote unchained JSONL. Handing those classes to
``import secondbrain_mcp`` users as the package's public API advertised safety
properties the objects did not have. The current building blocks live in
:mod:`secondbrain_mcp.core` (paths, locking, audit, atomic writes) and
:mod:`secondbrain_mcp.services` (notes, archive, review). The superseded v1
modules (``server.py``, ``tools.py``, ``retrieval.py``, ``hashing.py``,
``locking.py``, ``paths.py``, ``archive.py``, ``audit.py``) have been deleted.
"""

__version__ = "0.4.1"

__all__: list[str] = []
