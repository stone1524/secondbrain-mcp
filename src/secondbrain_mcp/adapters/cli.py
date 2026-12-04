"""CLI adapter: index, search, and inspect without an MCP client."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..core.config import ConfigError, load_settings
from .mcp_stdio import build_registry, dispatch, tool_manifest


def _settings():
    return load_settings()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="secondbrain", description=__doc__)
    parser.add_argument("--vault", help="Vault root (defaults to SB_VAULT_ROOT)")
    sub = parser.add_subparsers(dest="command", required=True)

    index_parser = sub.add_parser("index", help="Rebuild the index")
    index_parser.add_argument("--force", action="store_true")

    search_parser = sub.add_parser("search", help="Search the index")
    search_parser.add_argument("query")
    search_parser.add_argument("--limit", type=int, default=8)
    search_parser.add_argument("--mode", default="hybrid", choices=["hybrid", "lexical"])
    search_parser.add_argument("--paths", default="", help="Semicolon-separated prefixes")
    search_parser.add_argument("--include-archive", action="store_true")
    search_parser.add_argument("--json", action="store_true")

    sub.add_parser("status", help="Index health")
    sub.add_parser("tools", help="Print the tool manifest as JSON")
    ctx_parser = sub.add_parser("context", help="Print L0 AI boot context snapshot")
    ctx_parser.add_argument("--max-catalog", type=int, default=100)
    ctx_parser.add_argument("--include-archive", action="store_true")
    cleanup_parser = sub.add_parser(
        "cleanup", help="Detect cleanup candidates and optionally auto-archive objective ones"
    )
    cleanup_parser.add_argument("--apply", action="store_true", help="Execute objective auto-archive (default dry-run)")
    cleanup_parser.add_argument("--dry-run", action="store_true", help="Plan only (default)")
    cleanup_parser.add_argument("--policy", default="", help="Optional cleanup-policy.json path")
    cleanup_parser.add_argument("--max-per-run", type=int, default=200)
    queue_parser = sub.add_parser("review", help="List items awaiting a human decision")
    queue_parser.add_argument("--limit", type=int, default=50)
    eval_parser = sub.add_parser(
        "eval",
        help="Build cases from the vault and score retrieval (recall@5 gates)",
    )
    eval_parser.add_argument(
        "--semantic",
        action="store_true",
        help="Enable the embedding backend (slower; model cache required)",
    )
    eval_parser.add_argument("--out", default="", help="Write the JSON report here")

    args = parser.parse_args(argv)
    try:
        settings = load_settings(vault_root=args.vault) if args.vault else _settings()
        tools, settings = build_registry(settings)
    except ConfigError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2

    if args.command == "index":
        payload = dispatch("index_rebuild", {"force": args.force}, tools)
    elif args.command == "eval":
        # The nightly quality stage: build cases from the vault, score them
        # against the serving index, print the four gates. Delegates to the
        # harness so the CLI and the documented `python -m ...eval.run` path
        # can never disagree about what "passed" means.
        import tempfile
        from contextlib import ExitStack

        from ..eval.build_cases import build
        from ..eval.run import main as eval_main

        cases = build(settings.vault_root)
        with ExitStack() as stack:
            workdir = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            cases_path = workdir / "cases.json"
            cases_path.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
            report_path = Path(args.out) if args.out else workdir / "report.json"
            argv = ["--cases", str(cases_path), "--report", str(report_path)]
            if args.semantic:
                argv.append("--semantic")
            # Pass the already-resolved settings: the harness must score the
            # same vault the cases were built from. Re-loading settings from the
            # environment ignored --vault, so the cases named one vault's notes
            # while the scoring index belonged to another — every case missed
            # and the nightly run failed for the wrong reason.
            return eval_main(argv, settings=settings)
    elif args.command == "search":
        prefixes = [part for part in args.paths.split(";") if part]
        payload = dispatch(
            "search",
            {
                "query": args.query,
                "limit": args.limit,
                "mode": args.mode,
                "paths": prefixes,
                "include_archive": args.include_archive,
            },
            tools,
        )
    elif args.command == "status":
        payload = dispatch("index_status", {}, tools)
    elif args.command == "context":
        payload = dispatch(
            "vault_context",
            {"max_catalog": args.max_catalog, "include_archive": args.include_archive},
            tools,
        )
    elif args.command == "cleanup":
        from ..core.audit import AuditLog
        from ..services.archive import ArchiveService
        from ..services.cleanup import OBJECTIVE_CATEGORIES, run_auto_archive
        from ..tools.registry import _mark_index_dirty_paths

        enabled = True
        categories = list(OBJECTIVE_CATEGORIES)
        max_per_run = int(args.max_per_run)
        if args.policy:
            policy_path = Path(args.policy)
            if policy_path.exists():
                pol = json.loads(policy_path.read_text(encoding="utf-8"))
                auto = pol.get("auto_archive") or {}
                enabled = auto.get("enabled", True) is not False
                if isinstance(auto.get("categories"), list):
                    categories = [str(c) for c in auto["categories"]]
                raw_max = auto.get("max_per_run")
                if isinstance(raw_max, int) and raw_max > 0:
                    max_per_run = raw_max
        do_dry_run = (not args.apply) or bool(args.dry_run)
        archiver = ArchiveService(
            root=settings.vault_root,
            audit=AuditLog(settings.audit_log, agent_label=settings.agent_label or "cli-cleanup"),
            archive_dirname=settings.archive_dirname,
            lock_dir=settings.lock_dir,
            stale_lock_seconds=settings.stale_lock_seconds,
        )
        payload = run_auto_archive(
            settings.vault_root,
            archiver,
            enabled=enabled,
            categories=categories,
            max_per_run=max_per_run,
            dry_run=do_dry_run,
        )
        if not do_dry_run and payload.get("moved_paths"):
            _mark_index_dirty_paths(settings.rag_db, payload["moved_paths"])
    elif args.command == "review":
        payload = dispatch("review_queue", {"limit": args.limit}, tools)
    else:
        payload = tool_manifest(tools)

    if args.command == "search" and not getattr(args, "json", False) and not payload.get("isError"):
        for hit in payload.get("hits", []):
            print(f"{hit['score']:.4f}  {hit['note']}" + (f"  [{hit['heading']}]" if hit["heading"] else ""))
        if not payload.get("hits"):
            reason = payload.get("empty_reason", {})
            print(f"(no hits) {reason.get('detail') or reason.get('reason', '')}".strip())
        return 0

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    _ = settings
    # `tools` prints the manifest, which is a JSON *list*, not a response
    # payload: testing `payload.get("isError")` on it crashed with
    # AttributeError after the manifest had already been printed.
    return 1 if isinstance(payload, dict) and payload.get("isError") else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
