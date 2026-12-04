"""Hash-chained audit trail with intent/outcome pairs.

The previous audit wrote one line *before* the mutation and no line after it, so
a rejected write was indistinguishable from an accepted one, and there was no
fsync. Three changes:

* every mutation records ``intent`` then ``outcome`` (with ``ok`` or an error code);
* each record carries ``prev`` — the SHA-256 of the previous record — so a
  deleted or reordered line is detectable;
* appends are fsynced.

This is tamper-*evident*, not tamper-*proof*: the threat model is an agent
mishap or a duplicated write, not a local attacker rewriting history.
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from .atomic import append_durable
from .errors import GatewayError
from .locking import FileLock, LockConflictError

# How long record() keeps retrying for the cross-process append lock before
# giving up. A record is an append+fsync of one short line, so honest
# contention clears in milliseconds; the bound exists so a wedged writer
# surfaces as an error instead of hanging the mutation forever.
_APPEND_RETRY_SECONDS = 5.0

# The backward tail read starts this big (records are short JSON lines) and
# widens only when the end of the file is torn; the whole log is read at most
# once, in the pathological case, instead of once per record.
_TAIL_WINDOW = 4096


class AuditLog:
    GENESIS = "0" * 64

    # Class-level, not instance-level: the same process can hold several
    # AuditLog objects over one file (a service and a verifier), and they must
    # not race each other for the same lock *file*. Cross-process exclusion is
    # the FileLock below.
    _append_gate = threading.Lock()

    def __init__(self, log_path: Path | str, agent_label: str | None = None):
        self.log_path = Path(log_path)
        self.agent_label = agent_label
        self._last_hash = self._read_last_hash()

    def _read_last_hash(self) -> str:
        """The hash of the last complete record, read from a bounded tail.

        The log is append-only, so the newest chain link is the last
        newline-terminated line. The forward scan this replaces read every
        byte of a file that only grows, which made each record O(log size) —
        and, summed over a lifetime of appends, O(L²). The backward scan reads
        a fixed tail and widens it only while the end is torn; a torn line
        (an older, unfsynced writer) is skipped exactly as the forward scan
        skipped it.
        """
        if not self.log_path.exists():
            return self.GENESIS
        size = self.log_path.stat().st_size
        window = _TAIL_WINDOW
        while True:
            if size == 0:
                return self.GENESIS
            window = min(window, size)
            with self.log_path.open("rb") as stream:
                stream.seek(size - window)
                tail = stream.read(window)
            lines = tail.split(b"\n")
            # A fragment before the first newline is a line cut by the window
            # boundary; it is complete only when the window covers the file.
            if window < size:
                lines = lines[1:]
            # A trailing fragment without a newline is a torn append; it is
            # not part of the chain yet.
            if not tail.endswith(b"\n"):
                lines = lines[:-1]
            for raw in reversed(lines):
                line = raw.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if isinstance(record, dict) and record.get("hash"):
                    return str(record["hash"])
            if window >= size:
                # Nothing parseable anywhere: an empty or fully torn log
                # chains from genesis, as the forward scan concluded.
                return self.GENESIS
            window *= 8

    def record(
        self,
        operation: str,
        note: str,
        *,
        phase: str = "intent",
        durable: bool = True,
        **details,
    ) -> str:
        with AuditLog._append_gate:
            return self._record_serialized(
                operation, note, phase=phase, durable=durable, **details
            )

    def _record_serialized(
        self,
        operation: str,
        note: str,
        *,
        phase: str,
        durable: bool = True,
        **details,
    ) -> str:
        # Reserved keys are set below and cannot be overridden by a caller's
        # detail payload; a collision would otherwise be a TypeError at runtime.
        extra = {
            key: value
            for key, value in details.items()
            if key not in ("operation", "phase", "note", "at", "agent", "prev", "hash")
        }
        payload = {
            "at": datetime.now(timezone.utc).isoformat(),
            "agent": self.agent_label,
            "operation": operation,
            "phase": phase,
            "note": note,
            **extra,
        }
        body = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        # Cross-process serialization on the audit file itself, and the previous
        # hash is re-read *under* that lock. The value cached at construction is
        # only a fast path: two writer processes (or threads) that each chained
        # from a once-read value would fork the chain on their first interleaved
        # append, and verify() would then report every later record — genuine or
        # not — as tampered.
        deadline = time.monotonic() + _APPEND_RETRY_SECONDS
        delay = 0.005
        while True:
            try:
                with FileLock(
                    self.log_path.parent,
                    self.log_path,
                    stale_after_seconds=30.0,
                    relative_name="audit-append",
                ):
                    last = self._read_last_hash()
                    digest = sha256(f"{last}{body}".encode()).hexdigest()
                    payload["prev"] = last
                    payload["hash"] = digest
                    append_durable(
                        self.log_path,
                        json.dumps(payload, ensure_ascii=False) + "\n",
                        sync=durable,
                    )
                    self._last_hash = digest
                    return digest
            except LockConflictError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 0.2)

    def verify(self) -> tuple[bool, str | None]:
        """Recompute the chain. Returns (ok, first_bad_line_operation)."""
        expected = self.GENESIS
        if not self.log_path.exists():
            return True, None
        with self.log_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    return False, "unparseable"
                claimed = record.pop("hash", None)
                prev = record.pop("prev", None)
                body = json.dumps(record, ensure_ascii=False, sort_keys=True)
                actual = sha256(f"{expected}{body}".encode()).hexdigest()
                if prev != expected or claimed != actual:
                    return False, str(record.get("operation"))
                expected = claimed
        return True, None


@contextmanager
def audited(audit: AuditLog, operation: str, note: str):
    """Uniform intent/outcome framing for one mutating service call.

    The contract in this module's docstring — every mutation records ``intent``
    then an ``outcome`` carrying ``ok`` or an error code — was previously
    enforced by hand inside each service method, and the rejection paths
    drifted: a refused write left no trace at all, indistinguishable from
    a call that never happened. This framing records ``intent`` on entry and
    exactly one ``outcome`` on exit, for success and for every failure class,
    so a rejected write is always visible in the log.

    Mutating only: reads must not come through here. ``note_read`` is the
    hottest call on the gateway (every mutation's description tells the
    caller to run it first), it leaves nothing to roll back, and the pair
    would double the lock+fsync cost on that path. Reads record a single
    ``outcome`` line — success and every failure class, so a refused read
    (above all a private-zone probe) still leaves a trace.

    Yields a dict the body may fill with extra outcome fields (e.g. the move
    destination); they are attached to the outcome record only.
    """
    audit.record(operation, note, phase="intent")
    details: dict = {}
    try:
        yield details
    except GatewayError as error:
        _record_outcome(
            audit, operation, note, ok=False, error=error.code, details=details, body_failed=True
        )
        raise
    except LockConflictError:
        _record_outcome(
            audit, operation, note, ok=False, error="LOCK_BUSY", details=details, body_failed=True
        )
        raise
    except Exception:
        _record_outcome(
            audit, operation, note, ok=False, error="INTERNAL", details=details, body_failed=True
        )
        raise
    else:
        _record_outcome(
            audit, operation, note, ok=True, error=None, details=details, body_failed=False
        )


def _record_outcome(
    audit: AuditLog,
    operation: str,
    note: str,
    *,
    ok: bool,
    error: str | None,
    details: dict,
    body_failed: bool,
) -> None:
    payload = dict(details)
    if error:
        payload["error"] = error
    # While an exception is already propagating, a failing audit write must not
    # replace the caller's actual error (a hash conflict reported as a lock
    # timeout would be worse than no outcome line); on the success path an
    # audit failure is a real failure and propagates. Which case we are in is
    # passed in explicitly: the previous `sys.exc_info()[0] is None` probe was
    # evaluated *inside* this handler, where exc_info is never None, so the
    # propagate arm was dead code and the success path silently swallowed
    # audit-write failures.
    try:
        audit.record(operation, note, phase="outcome", ok=ok, **payload)
    except Exception:
        if not body_failed:
            raise
