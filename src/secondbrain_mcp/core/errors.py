"""Error contract.

The MCP SDK maps any plain exception to ``"Error executing tool X"``, discarding
the message. The previous system's carefully-worded recovery hints ("retry with
the current content hash") therefore never reached the model — the entire
optimistic-concurrency contract was invisible over the wire.

Every failure the caller can act on is a ``GatewayError`` carrying a stable code
and an explicit recovery instruction; the adapter is responsible for rendering
both onto the wire.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GatewayError(Exception):
    code: str
    message: str
    recovery: str | None = None
    details: dict = field(default_factory=dict)

    def __str__(self) -> str:
        text = f"[{self.code}] {self.message}"
        if self.recovery:
            text = f"{text} — {self.recovery}"
        return text

    def to_payload(self) -> dict:
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "recovery": self.recovery,
                **({"details": self.details} if self.details else {}),
            }
        }


class PathDenied(GatewayError):
    def __init__(self, message: str = "path outside permitted area"):
        super().__init__("PATH_DENIED", message, "path:vault_relative_readable")


class PrivateDenied(GatewayError):
    def __init__(self, message: str = "private zone denied"):
        super().__init__("PRIVATE_DENY", message, "zone:outside_95_private")


class HashConflict(GatewayError):
    def __init__(
        self,
        message: str = "note changed since read",
        *,
        actual_hash: str | None = None,
        total_length: int | None = None,
    ):
        details: dict = {}
        if actual_hash is not None:
            details["actual_hash"] = actual_hash
        if total_length is not None:
            details["total_length"] = total_length
        super().__init__(
            "HASH_CONFLICT",
            message,
            "note_read->expected_hash",
            details=details,
        )


class LockBusy(GatewayError):
    def __init__(self, message: str = "note locked by another writer"):
        super().__init__("LOCK_BUSY", message, "retry_after_delay")


class HashRequired(GatewayError):
    def __init__(self) -> None:
        super().__init__(
            "HASH_REQUIRED",
            "expected_hash required",
            "note_read->expected_hash",
        )


class NoteNotFound(GatewayError):
    def __init__(self, note: str) -> None:
        super().__init__("NOTE_NOT_FOUND", f"not found: {note}", "note_list->check_path")


class InvalidArguments(GatewayError):
    def __init__(self, message: str, recovery: str | None = None):
        super().__init__("INVALID_ARGUMENTS", message, recovery or "check_tool_schema")
