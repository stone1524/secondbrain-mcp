"""MCP stdio adapter.

This is the only module that knows about the wire. Its job is to render
:class:`GatewayError` faithfully: the SDK's default behaviour is to replace any
plain exception with ``"Error executing tool X"``, which discards the message and
the recovery instruction. A caller that is told only "error" cannot re-read the
note and retry, so the optimistic-concurrency contract silently stops working.

Errors are therefore returned inside a *result* whose body carries the full
``isError`` envelope (message + recovery), with the protocol-level ``is_error``
flag set so clients that read the flag — not the body — also see the failure;
the content still carries everything the model needs to self-correct, and only
genuinely unexpected exceptions are allowed to escape to the SDK.

Successful results are the gateway's own rendering: one line of compact JSON
as the text block (the SDK's default ``indent=2`` serialization bills the
model for every byte of whitespace), plus ``structuredContent`` carrying the
same payload for clients that parse it natively. The return annotation
``Annotated[CallToolResult, <response model>]`` publishes each tool's
outputSchema and lets the handler's CallToolResult pass through the SDK
unchanged — the wire tests in tests/e2e/test_mcp_wire.py assert the compact
text, the structuredContent mirror and the outputSchema listing verbatim.
"""

from __future__ import annotations

import inspect
import json
import sys
import threading
from typing import Annotated, Any

from mcp_types import CallToolResult, TextContent

from ..core.audit import AuditLog
from ..core.config import ConfigError, Settings, load_settings
from ..core.errors import GatewayError
from ..index.embed import LexicalOnlyEmbedder, build_embedder
from ..index.indexer import Indexer
from ..index.searcher import Searcher
from ..services.archive import ArchiveService
from ..services.notes import NoteService
from ..services.review import ReviewService
from ..tools.registry import ToolSpec, build_tools, validate_arguments


def build_registry(settings: Settings | None = None) -> tuple[dict[str, ToolSpec], Settings]:
    tools, settings, _ = _build_registry(settings)
    return tools, settings


def _build_registry(
    settings: Settings | None = None,
) -> tuple[dict[str, ToolSpec], Settings, Any]:
    """build_registry() plus the embedder it built.

    The startup prewarm thread needs the embedder instance, and several tests
    and the CLI pin build_registry's two-tuple signature, so the extra value
    travels on this internal sibling instead of widening the public one.
    """
    settings = settings or load_settings()
    settings.state_root.mkdir(parents=True, exist_ok=True)
    audit = AuditLog(settings.audit_log, agent_label=settings.agent_label)
    degraded_reason: str | None = None
    try:
        embedder = build_embedder(
            settings.embed_model,
            enabled=settings.semantic_enabled,
            cache_dir=settings.model_cache,
            batch_size=settings.embed_batch,
        )
    except Exception as error:  # noqa: BLE001 - a missing model must degrade, not crash startup
        embedder = LexicalOnlyEmbedder()
        # Degrading silently broke the mode=hybrid promise: diagnostics said
        # semantic_enabled=false while nothing explained why. The reason is
        # surfaced on index_status and every degraded search instead.
        degraded_reason = str(error) or error.__class__.__name__

    notes = NoteService(
        root=settings.vault_root,
        inbox_folders=settings.inbox_folders,
        lock_dir=settings.lock_dir,
        audit=audit,
        stale_lock_seconds=settings.stale_lock_seconds,
        rag_db=settings.rag_db,
    )
    archive = ArchiveService(
        root=settings.vault_root,
        audit=audit,
        archive_dirname=settings.archive_dirname,
        lock_dir=settings.lock_dir,
        stale_lock_seconds=settings.stale_lock_seconds,
    )
    review = ReviewService(root=settings.vault_root)
    indexer = Indexer(settings.vault_root, settings.rag_db, embedder=embedder)
    searcher = Searcher(
        settings.rag_db,
        embedder=embedder,
        rrf_k=settings.rrf_k,
        rrf_depth=settings.rrf_depth,
        semantic_floor=settings.semantic_floor,
        semantic_floor_cross=settings.semantic_floor_cross,
        semantic_min_tokens=settings.semantic_min_tokens,
        stub_body_chars=settings.stub_body_chars,
        stub_penalty=settings.stub_penalty,
    )
    return (
        build_tools(
            notes=notes,
            archive=archive,
            review=review,
            indexer=indexer,
            searcher=searcher,
            embedder=embedder,
            lock_dir=settings.lock_dir,
            # The two index-rebuild lock sites take their window from this kwarg
            # (see the build_tools signature in tools/registry.py). Omitting it
            # here silently pinned the window to build_tools' parameter default
            # and made SB_INDEX_REBUILD_LOCK_STALE_SECONDS a no-op in the
            # bundled stdio server.
            index_rebuild_lock_stale_seconds=settings.index_rebuild_lock_stale_seconds,
            vault_root=settings.vault_root,
            is_demo_vault=settings.is_demo_vault,
            degraded_reason=degraded_reason,
        ),
        settings,
        embedder,
    )


def start_prewarm(embedder: Any, settings: Settings) -> threading.Thread | None:
    """Load the embedding backend on a daemon thread; never block or raise.

    Returns the started thread, or None when there is nothing to warm: prewarm
    is off (SB_RAG_PREWARM=0), or the embedder has no ``prewarm`` — a
    LexicalOnlyEmbedder (pure-lexical mode, or a startup that already degraded
    to lexical) has no ONNX session to load, so a thread for it would be a
    no-op pretending to be work.
    """
    if not settings.prewarm:
        return None
    prewarm = getattr(embedder, "prewarm", None)
    if not callable(prewarm):
        return None
    # The thread body must swallow everything: a crash here would surface as an
    # unhandled exception in a thread nobody joins, and startup must never be
    # blocked on, or taken down by, an optional optimization. prewarm() itself
    # already returns False for a load failure; anything reaching this handler
    # is unexpected, so it goes to stderr (the protocol owns stdout) instead of
    # disappearing.
    def _warm() -> None:
        try:
            prewarm()
        except Exception as error:  # noqa: BLE001 - prewarm is best-effort by contract
            print(f"Embedding prewarm failed: {error}", file=sys.stderr)

    thread = threading.Thread(target=_warm, daemon=True, name="sb-embed-prewarm")
    thread.start()
    return thread


def _error_payload(error: GatewayError) -> dict:
    return {"isError": True, **error.to_payload()}


def _wire_json(payload: dict) -> str:
    """One line, no indent: whitespace on the wire is a token the model pays
    for on every response."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _result_for(spec: ToolSpec, payload: dict) -> CallToolResult:
    """Render one dispatch result onto the wire.

    A body carrying ``isError`` is the error envelope: compact text, the
    protocol-level flag set, no structuredContent (the shape is cross-tool and
    deliberately not part of any tool's outputSchema). Anything else parses
    through the tool's response contract — a ValidationError here is a
    programming error and escapes loudly — and ships as compact text plus
    structuredContent carrying the same payload.
    """
    if payload.get("isError"):
        return CallToolResult(
            is_error=True,
            content=[TextContent(type="text", text=_wire_json(payload))],
        )
    spec.output_model.model_validate(payload)
    return CallToolResult(
        content=[TextContent(type="text", text=_wire_json(payload))],
        structured_content=payload,
    )


def main() -> None:  # pragma: no cover - exercised by e2e tests in a subprocess
    from mcp.server.mcpserver import MCPServer

    try:
        tools, settings, embedder = _build_registry()
    except ConfigError as error:
        # An uncaught ConfigError died with a raw traceback *before* the
        # protocol started, so the MCP client only ever saw a closed stream
        # and the recovery hint was buried in stderr noise it never reads.
        # One actionable line, named after the variable to fix, is what the
        # operator actually gets. (The CLI adapter renders the same error
        # class the same way.)
        print(
            f"Configuration error: {error}",
            "Set SB_VAULT_ROOT to an existing vault directory.",
            file=sys.stderr,
        )
        sys.exit(2)
    server = MCPServer("secondbrain-mcp")

    for name, spec in tools.items():
        _register(server, name, spec)

    # The ONNX session load (~seconds on a cold cache) otherwise lands inside
    # the first hybrid query, after the client has already timed out waiting
    # for it. A daemon thread warms it while the protocol starts; daemon so a
    # client that never queries does not keep the process alive at shutdown.
    start_prewarm(embedder, settings)

    server.run()


def _register(server, name: str, spec: ToolSpec) -> dict:
    """Register one tool with a signature derived from its declared schema.

    The SDK infers the JSON schema from the function signature, so a bare
    ``**kwargs`` wrapper would publish a tool with no arguments and every client
    would reject the real ones. The wrapper dispatches through ``**kwargs`` but
    carries a synthesized ``__signature__`` that the SDK reads; the return
    annotation publishes the tool's response contract (outputSchema) and lets
    the handler's own CallToolResult pass through the SDK unchanged.
    """
    properties = spec.input_schema.get("properties", {})
    required = set(spec.input_schema.get("required", []))
    ordered_properties = [
        *(item for item in properties.items() if item[0] in required),
        *(item for item in properties.items() if item[0] not in required),
    ]
    parameters = [
        inspect.Parameter(
            argument,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=inspect.Parameter.empty if argument in required else None,
            annotation=_annotation_for(schema),
        )
        for argument, schema in ordered_properties
    ]
    signature = inspect.Signature(
        parameters,
        return_annotation=Annotated[CallToolResult, spec.output_model],
    )

    def handler(**kwargs: Any) -> CallToolResult:
        try:
            # The SDK passes every declared property, including omitted optional
            # ones as None. Dropping them lets each service's own defaults apply
            # instead of being overwritten by an explicit None.
            arguments = {
                key: value for key, value in kwargs.items() if value is not None
            }
            # The declared schema (enum / minimum / maximum / types) is enforced
            # here, on the wire path, exactly as dispatch() does in-process —
            # otherwise the published schema is a lie the server never checks.
            validate_arguments(spec, arguments)
            return _result_for(spec, spec.handler(**arguments))
        except GatewayError as error:
            return _result_for(spec, _error_payload(error))

    handler.__name__ = name
    handler.__doc__ = spec.description
    handler.__signature__ = signature  # type: ignore[attr-defined]
    server.tool(name=name, description=spec.description)(handler)
    # Preserve the rich declared input_schema (enums, nested items, parameter
    # descriptions) instead of the bare Python-type schema synthesized by the SDK.
    tool_manager = getattr(server, "_tool_manager", None)
    registered = getattr(tool_manager, "_tools", {}).get(name) if tool_manager is not None else None
    if registered is not None and hasattr(registered, "parameters"):
        registered.parameters = spec.input_schema
    return {"name": name, "description": spec.description, "inputSchema": spec.input_schema}


def _annotation_for(schema: dict):
    return {
        "integer": int,
        "number": float,
        "boolean": bool,
        "array": list,
        "object": dict,
    }.get(schema.get("type"), str)


def dispatch(name: str, arguments: dict, tools: dict[str, ToolSpec]) -> dict:
    """In-process dispatch used by tests and the CLI.

    Kept separate from the MCP wiring so the same contract can be asserted
    without a subprocess.
    """
    spec = tools.get(name)
    if spec is None:
        return {
            "isError": True,
            "error": {
                "code": "UNKNOWN_TOOL",
                "message": f"Unknown tool: {name}",
                "recovery": f"Available tools: {sorted(tools)}",
            },
        }
    try:
        validate_arguments(spec, arguments)
        return spec.handler(**arguments)
    except GatewayError as error:
        return _error_payload(error)
    except TypeError as error:
        return {
            "isError": True,
            "error": {
                "code": "INVALID_ARGUMENTS",
                "message": str(error),
                "recovery": "Check the tool schema for required fields",
            },
        }


def tool_manifest(tools: dict[str, ToolSpec]) -> list[dict]:
    return [
        {"name": spec.name, "description": spec.description, "inputSchema": spec.input_schema}
        for spec in tools.values()
    ]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
