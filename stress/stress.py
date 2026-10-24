"""Concurrency and crash-consistency stress test for the secondbrain-mcp gateway.

Gates the guarantees the write path claims but had never exercised: the audit
hash chain stays verifiable under concurrent writers, and an archive
interrupted mid-flight leaves a manifest that can be rolled back completely.

Run from the workspace root with the project venv's python:

    secondbrain-mcp/.venv/Scripts/python.exe secondbrain-mcp/stress/stress.py

Standard library only. Everything is built inside a system temp directory; the
real vault (E:\\Obsidian-AI-Hub) is never touched, and no SB_* environment
variable is consulted because Settings objects are constructed explicitly.

Legs
----
1. Concurrency leg: a temporary vault, then 3 worker subprocesses
   (multiprocessing spawn contexts) each performing 30 mixed mutating
   operations (note_create / note_append / note_patch / note_move) through
   ``build_registry`` + ``dispatch`` - the same path the MCP stdio adapter
   uses - including the mandatory note_read -> expected_hash protocol.
   Workers contend on 3 shared inbox notes; HASH_CONFLICT and LOCK_BUSY are
   protocol outcomes and are retried, never bypassed.
2. Crash leg: a subprocess archives 40 notes in one batch and is terminated
   mid-run.  The pending manifest must be self-consistent and ``restore()``
   must roll back every already-moved entry.

Assertions: AuditLog.verify() == True, no live lock files left in lock_dir,
SQLite PRAGMA integrity_check == ok on the index, no orphaned halves of
completed moves (source and destination existing at once), no stray *.tmp
files, full crash rollback.

Output: human progress on stderr; a single JSON object on the LAST stdout
line: {"checks":[{"check":...,"ok":bool,"detail":...},...]}.
Exit code 0 iff every check passed. Total wall time budget: 3 minutes.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import sqlite3
import sys
import tempfile
import time
import traceback
from pathlib import Path

# Make the package importable even without the editable install.
_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from secondbrain_mcp.adapters.mcp_stdio import build_registry, dispatch
from secondbrain_mcp.core.audit import AuditLog
from secondbrain_mcp.core.config import Settings

# Protocol error codes that the optimistic-concurrency contract defines and
# that a well-behaved client is expected to retry (core/errors.py).
RETRYABLE = {"HASH_CONFLICT", "LOCK_BUSY"}

WORKERS = 3
OPS_PER_WORKER = 30
CRASH_NOTES = 40
STALE_LOCK_SECONDS = 2.0
# The restore dispatch runs only after any lock file the crashed child held
# has aged past stale_lock_seconds, so FileLock._rotate_stale_lock() (which
# runs at acquire time, core/locking.py:92) recovers it through the gateway's
# own mechanism instead of the test deleting anything by hand.
STALE_SETTLE = STALE_LOCK_SECONDS + 0.6

SHARED_FOLDERS = ("Web", "Conversations", "Files")
SHARED_NOTES = {f: f"00_Inbox/{f}/shared-{f.lower()}.md" for f in SHARED_FOLDERS}


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def make_settings(vault: Path, state: Path) -> Settings:
    return Settings(
        vault_root=vault.resolve(),
        state_root=state,
        agent_label="stress",
        rag_db=state / "index.db",
        audit_log=state / "logs" / "gateway-audit.jsonl",
        lock_dir=state / "locks",
        # Lexical-only embedding backend: deterministic, no model download,
        # no network (index/embed.py build_embedder honours enabled=False).
        # The index DB and its integrity check are unaffected.
        semantic_enabled=False,
        # Crashed-subprocess lock files must become rotatable within the test
        # budget; healthy locks here are held for milliseconds, so this only
        # ever applies to leftovers of the hard kill in the crash leg.
        stale_lock_seconds=STALE_LOCK_SECONDS,
    )


def vault_path(vault: Path, rel: str) -> Path:
    """Join a vault-relative path and prove containment.

    Every path that comes out of a JSON document (an archive manifest, a
    worker report) is untrusted input as far as this harness is concerned; it
    is resolved against the temp vault and refused if it escapes. Same rule
    the gateway itself applies through NotePath.parse (core/policy.py:183).
    """
    root = vault.resolve()
    candidate = (root / rel).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError(f"path escapes the vault: {rel!r}")
    return candidate


def iter_vault_files(root: Path):
    """Yield every file under root via os.walk (no glob patterns)."""
    for directory, _dirnames, filenames in os.walk(root):
        for name in filenames:
            yield Path(directory) / name


def spawn(target, args) -> multiprocessing.process.BaseProcess:
    """Start a real OS subprocess running ``target(*args)`` (spawn context)."""
    context = multiprocessing.get_context("spawn")
    process = context.Process(target=target, args=args)
    process.start()
    return process


# --------------------------------------------------------------------------- #
# helpers shared by parent and children
# --------------------------------------------------------------------------- #


def attempt(registry, tool: str, args: dict, *, hash_note,
            codes_seen: list, max_tries: int = 12):
    """One mutating dispatch under the hash protocol, retrying the two
    protocol errors (HASH_CONFLICT / LOCK_BUSY) with jittered backoff.

    Returns (payload_or_None, tries, terminal_code_or_None). A None payload
    with a non-None code means the op ended in a non-retryable error; a None
    payload with code "EXHAUSTED" means retries ran out.
    """
    last_code = None
    for tries in range(max_tries):
        call = dict(args)
        if hash_note is not None:
            read = dispatch("note_read", {"note": hash_note}, registry)
            if read.get("isError"):
                last_code = read["error"]["code"]
                codes_seen.append(last_code)
                return None, tries, last_code  # reads never fail in this design
            call["expected_hash"] = read["hash"]
        payload = dispatch(tool, call, registry)
        if not payload.get("isError"):
            return payload, tries, None
        code = payload["error"]["code"]
        last_code = code
        codes_seen.append(code)
        if code not in RETRYABLE:
            return None, tries, code
        # Retry backoff: deterministic time-derived jitter (0-24 ms). No
        # randomness source is needed - contention windows are milliseconds.
        jitter = (time.monotonic_ns() // 1_000_000) % 25
        time.sleep(0.01 + jitter / 1000.0)
    return None, max_tries, "EXHAUSTED"


# --------------------------------------------------------------------------- #
# worker subprocess (concurrency leg)
# --------------------------------------------------------------------------- #


def worker_entry(worker_id: int, vault: Path, state: Path,
                 report_path: Path) -> None:
    """Process target: run the 30-op schedule, always write a report, and set
    the process exit code (0 = every op reached a successful terminal state).
    """
    try:
        report, clean = _worker_body(worker_id, vault, state)
    except BaseException as error:  # noqa: BLE001 - report, then fail the leg
        traceback.print_exc()
        report_path.write_text(
            json.dumps({"worker": worker_id, "unexpected": repr(error)}),
            encoding="utf-8")
        sys.exit(2)
    report_path.write_text(json.dumps(report, ensure_ascii=False),
                           encoding="utf-8")
    sys.exit(0 if clean else 3)


def _worker_body(worker_id: int, vault: Path, state: Path):
    registry, _ = build_registry(make_settings(vault, state))
    time.sleep(worker_id * 0.02)  # small stagger

    own: list = []           # {rel, target, moved, patched}
    tokens: list = []        # (shared_note_rel, token) awaiting patch
    moves: list = []
    creates: list = []
    ops: list = []
    codes_seen: list = []
    cycle = list(SHARED_FOLDERS)

    def noop(payload):
        return None

    for i in range(OPS_PER_WORKER):
        k = i % 10
        kind = tool = None
        args: dict = {}
        hash_note = None
        on_ok = noop

        if k in (0, 5):  # note_create (k=5 reuses a name -> collision suffix)
            filename = (f"w{worker_id:02d}-dup.md" if k == 5
                        else f"w{worker_id:02d}-n{i:02d}.md")
            kind, tool = "create", "note_create"
            args = {
                "folder": "Web",
                "filename": filename,
                "content": f"# w{worker_id} note {i}\n\n"
                           f"sentinel-{worker_id:02d}-{i:02d}\n",
            }
            new_note = {"rel": "", "target": f"sentinel-{worker_id:02d}-{i:02d}",
                        "moved": False, "patched": False}

            def on_ok(payload, new_note=new_note):
                new_note["rel"] = payload["created"]
                own.append(new_note)
                creates.append({"rel": payload["created"],
                                "result": payload["result"]})

        elif k in (1, 6):  # note_append on a contended shared note
            note = SHARED_NOTES[cycle[i % 3]]
            token = f"token-{worker_id:02d}-{i:02d}"
            kind, tool = "append_shared", "note_append"
            args = {"note": note, "content": token}
            hash_note = note

            def on_ok(payload, note=note, token=token):
                tokens.append((note, token))

        elif k in (2, 7):  # note_patch on one of this worker's own notes
            cand = next((n for n in own
                         if not n["patched"] and not n["moved"]), None)
            if cand is None:  # schedule safety valve; not expected
                note = SHARED_NOTES[cycle[i % 3]]
                kind, tool = "append_shared", "note_append"
                args = {"note": note,
                        "content": f"fallback-{worker_id:02d}-{i:02d}"}
                hash_note = note
            else:
                kind, tool = "patch_own", "note_patch"
                args = {
                    "note": cand["rel"],
                    "operation": "replace",
                    "target": cand["target"],
                    "content": cand["target"] + "-patched",
                    "preview": False,
                }
                hash_note = cand["rel"]

                def on_ok(payload, cand=cand):
                    cand["patched"] = True
                    cand["target"] += "-patched"

        elif k in (3, 8):  # note_move of an own note into 10_Projects
            cand = next((n for n in own if not n["moved"]), None)
            if cand is None:  # schedule safety valve; not expected
                note = SHARED_NOTES[cycle[i % 3]]
                kind, tool = "append_shared", "note_append"
                args = {"note": note,
                        "content": f"fallback-{worker_id:02d}-{i:02d}"}
                hash_note = note
            else:
                kind, tool = "move", "note_move"
                # Unique destination per move: note_move refuses an existing
                # destination outright (services/notes.py:494), and a later
                # dup-name create can re-occupy the vacated inbox path, so a
                # destination derived from the source name would collide with
                # an earlier move of the same name.
                destination = f"10_Projects/m{worker_id:02d}-{len(moves):02d}.md"
                args = {"note": cand["rel"], "destination": destination}
                hash_note = cand["rel"]

                def on_ok(payload, cand=cand):
                    cand["moved"] = True
                    moves.append({"from": cand["rel"],
                                  "to": payload["destination"]})
                    cand["rel"] = payload["destination"]

        elif k == 4:  # note_patch on a contended shared note (own unique token)
            if tokens:
                note, token = tokens.pop(0)
                kind, tool = "patch_shared", "note_patch"
                args = {
                    "note": note,
                    "operation": "replace",
                    "target": token,
                    "content": token + "-p",
                    "preview": False,
                }
                hash_note = note
            else:  # not expected: a token is always appended at k=1 first
                note = SHARED_NOTES[cycle[i % 3]]
                kind, tool = "append_shared", "note_append"
                args = {"note": note,
                        "content": f"fallback-{worker_id:02d}-{i:02d}"}
                hash_note = note

        else:  # k == 9: note_append to an already-moved own note, new path
            moved_notes = [n for n in own if n["moved"]]
            if moved_notes:
                target_note = moved_notes[0]["rel"]  # already the new path
                kind = "append_moved"
            else:
                target_note = SHARED_NOTES[cycle[i % 3]]
                kind = "append_shared"
            tool = "note_append"
            args = {"note": target_note,
                    "content": f"tail-{worker_id:02d}-{i:02d}"}
            hash_note = target_note

        payload, tries, code = attempt(registry, tool, args, hash_note=hash_note,
                                       codes_seen=codes_seen)
        ops.append({"i": i, "kind": kind, "ok": code is None,
                    "tries": tries, "code": code})
        if code is None:
            on_ok(payload)

    report = {
        "worker": worker_id,
        "ops": ops,
        "moves": moves,
        "creates": creates,
        "codes_seen": sorted(set(codes_seen)),
        "retries": sum(op["tries"] for op in ops),
    }
    return report, all(op["ok"] for op in ops)


# --------------------------------------------------------------------------- #
# crash subprocess
# --------------------------------------------------------------------------- #


def crash_entry(vault: Path, state: Path, prefix: str, count: int) -> None:
    """Process target: read every hash, then archive the whole batch in one
    dispatch. The parent terminates this process somewhere inside the move
    loop that follows the `pending` manifest write.
    """
    registry, _ = build_registry(make_settings(vault, state))
    requests = []
    for j in range(count):
        rel = f"00_Inbox/Files/{prefix}-{j:03d}.md"
        read = dispatch("note_read", {"note": rel}, registry)
        if read.get("isError"):
            sys.exit(4)
        requests.append({"note": rel, "hash": read["hash"]})
    dispatch("archive", {"notes": requests, "dry_run": False}, registry)
    sys.exit(0)


# --------------------------------------------------------------------------- #
# parent: legs and checks
# --------------------------------------------------------------------------- #


class Checks:
    def __init__(self) -> None:
        self.items: list = []

    def add(self, name: str, ok: bool, detail: str) -> None:
        self.items.append({"check": name, "ok": bool(ok), "detail": detail})
        log(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    @property
    def all_ok(self) -> bool:
        return all(item["ok"] for item in self.items)


def seed_vault(registry) -> None:
    for folder in SHARED_FOLDERS:
        payload = dispatch("note_create", {
            "folder": folder,
            "filename": f"shared-{folder.lower()}.md",
            "content": f"# shared {folder}\n\nbody for {folder}\n",
        }, registry)
        if payload.get("isError"):
            raise RuntimeError(f"seed note_create failed: {payload['error']}")


def run_concurrency_leg(vault: Path, state: Path, tmp: Path):
    reports: list = []
    procs = []
    log(f"concurrency leg: {WORKERS} workers x {OPS_PER_WORKER} ops")
    t0 = time.monotonic()
    for wid in range(WORKERS):
        report_path = tmp / f"worker-{wid}.json"
        procs.append((wid, spawn(worker_entry,
                                 (wid, vault, state, report_path)),
                      report_path))
    failures = []
    for wid, proc, report_path in procs:
        proc.join(timeout=120)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=10)
            failures.append(f"worker {wid}: timed out after 120s and was killed")
            continue
        if proc.exitcode != 0:
            failures.append(f"worker {wid}: exit code {proc.exitcode}")
        if not report_path.exists():
            failures.append(f"worker {wid}: no report written")
        else:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if "unexpected" in report:
                failures.append(f"worker {wid}: unexpected {report['unexpected']}")
            reports.append(report)
    log(f"concurrency leg finished in {time.monotonic() - t0:.1f}s")
    return reports, failures


def check_concurrency(reports, failures, checks: Checks) -> None:
    detail_bits = []
    ok = not failures
    if failures:
        detail_bits.extend(failures)
    if len(reports) != WORKERS:
        ok = False
        detail_bits.append(f"reports collected: {len(reports)}/{WORKERS}")
    total_ops = sum(len(r["ops"]) for r in reports)
    failed_ops = [f"w{r['worker']}:i{o['i']}({o['kind']}:{o['code']})"
                  for r in reports for o in r["ops"] if not o["ok"]]
    if failed_ops:
        ok = False
        detail_bits.append(f"terminal failures: {failed_ops[:8]}")
    bad_codes = sorted({code for r in reports for code in r["codes_seen"]}
                       - set(RETRYABLE))
    if bad_codes:
        ok = False
        detail_bits.append(f"non-protocol error codes: {bad_codes}")
    if total_ops != WORKERS * OPS_PER_WORKER:
        ok = False
        detail_bits.append(f"ops executed: {total_ops}"
                           f" != {WORKERS * OPS_PER_WORKER}")
    retries = sum(r["retries"] for r in reports)
    detail_bits.append(
        f"{WORKERS} workers x {OPS_PER_WORKER} mixed ops completed; "
        f"{total_ops} executed, {retries} protocol retries, "
        f"codes seen: "
        f"{sorted({c for r in reports for c in r['codes_seen']}) or ['none']}")
    checks.add("concurrency_completed", ok, "; ".join(detail_bits))


def check_audit_chain(audit_path: Path, checks: Checks,
                      name: str = "audit_chain") -> None:
    lines = 0
    if audit_path.exists():
        with audit_path.open("r", encoding="utf-8") as stream:
            lines = sum(1 for line in stream if line.strip())
    ok, first_bad = AuditLog(audit_path).verify()
    detail = (f"AuditLog.verify() == True over {lines} records"
              if ok else
              f"chain broken at operation {first_bad!r} (of {lines} records)")
    checks.add(name, ok, detail)


def check_no_live_locks(lock_dir: Path, checks: Checks) -> None:
    live = sorted(p.name for p in lock_dir.glob("*.lock")) \
        if lock_dir.exists() else []
    history_dir = lock_dir / "history"
    history = len(list(history_dir.glob("*.lock"))) if history_dir.exists() else 0
    checks.add("no_live_locks", not live,
               f"{len(live)} live lock files remain in lock_dir "
               f"({history} retired into history/)" +
               (f"; live: {live[:5]}" if live else ""))


def check_index_integrity(rag_db: Path, registry, checks: Checks) -> None:
    report = dispatch("index_rebuild", {}, registry)
    if report.get("isError"):
        checks.add("index_integrity", False,
                   f"index_rebuild failed: {report['error']['code']}")
        return
    connection = sqlite3.connect(rag_db)
    try:
        rows = [row[0] for row in connection.execute("PRAGMA integrity_check")]
    finally:
        connection.close()
    ok = rows == ["ok"]
    checks.add("index_integrity", ok,
               f"PRAGMA integrity_check = {rows}; index rebuild indexed "
               f"{report['indexed']} docs, {report['chunks']} chunks, "
               f"{report['deactivated']} deactivated")


def check_no_orphans(vault: Path, reports, checks: Checks) -> None:
    problems = []
    moved = 0
    for report in reports:
        for entry in report["moves"]:
            try:
                src = vault_path(vault, entry["from"])
                dst = vault_path(vault, entry["to"])
            except ValueError as error:
                problems.append(str(error))
                continue
            moved += 1
            if src.exists() and dst.exists():
                problems.append(f"both sides exist: {entry['from']}"
                                f" -> {entry['to']}")
            elif not dst.exists():
                problems.append(f"destination missing: {entry['to']}")
            elif src.exists():
                problems.append(f"source not vacated: {entry['from']}")
    for path in iter_vault_files(vault):
        if path.name.endswith(".tmp"):
            problems.append(f"stray temp file: {path.relative_to(vault)}")
    created_rels = {c["rel"] for r in reports for c in r["creates"]}
    moved_from = {m["from"] for r in reports for m in r["moves"]}
    for rel in sorted(created_rels - moved_from):
        try:
            exists = vault_path(vault, rel).exists()
        except ValueError as error:
            problems.append(str(error))
            continue
        if not exists:
            problems.append(f"created note vanished: {rel}")
    checks.add("no_orphans", not problems,
               (f"{moved} completed moves verified (source vacated, destination "
                f"present); {len(created_rels)} creates accounted for; "
                f"no *.tmp leftovers") if not problems
               else f"{len(problems)} problems: {problems[:6]}")


def snapshot_manifests(manifest_dir: Path) -> set:
    if not manifest_dir.exists():
        return set()
    return set(manifest_dir.glob("*.json"))


def run_crash_leg(vault: Path, state: Path, registry, checks: Checks,
                  tmp: Path) -> None:
    count = CRASH_NOTES
    manifest_dir = vault / "98_Archive" / ".manifests"
    manual_dir = vault / "98_Archive" / "Review" / "manual"
    outcome = None
    before: set = set()
    for attempt in range(1, 4):
        prefix = f"crash{attempt}"
        log(f"crash leg attempt {attempt}: archiving {count} notes ({prefix}-*)")
        for j in range(count):
            payload = dispatch("note_create", {
                "folder": "Files",
                "filename": f"{prefix}-{j:03d}.md",
                "content": f"# crash {j}\n\nbody {prefix} {j}\n",
            }, registry)
            if payload.get("isError"):
                checks.add("crash_manifest_pending", False,
                           f"setup note_create failed: {payload['error']}")
                return
        before = snapshot_manifests(manifest_dir)
        proc = spawn(crash_entry, (vault, state, prefix, count))
        t0 = time.monotonic()
        threshold = max(4, count // 8)
        killed = False
        while time.monotonic() - t0 < 30.0:
            if not proc.is_alive():
                proc.join(timeout=5)
                rc = proc.exitcode
                if rc == 0:
                    outcome = ("finished", rc)
                    break
                checks.add("crash_manifest_pending", False,
                           f"crash child exited {rc} on its own")
                return
            newest = None
            state_value = None
            for candidate in sorted(manifest_dir.glob("*.json"),
                                    key=lambda p: p.stat().st_mtime,
                                    reverse=True):
                try:
                    parsed = json.loads(candidate.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                newest, state_value = candidate, parsed.get("state")
                break
            archived = 0
            if manual_dir.exists():
                for path in manual_dir.glob("*.md"):
                    if path.name.startswith(prefix + "-"):
                        archived += 1
            if (newest is not None and newest not in before
                    and state_value == "pending" and archived >= threshold):
                proc.terminate()
                proc.join(timeout=10)
                outcome = ("killed", proc.exitcode)
                killed = True
                break
            time.sleep(0.005)
        else:
            proc.kill()
            proc.join(timeout=10)
            outcome = ("deadline", proc.exitcode)
        if killed:
            break
        log(f"crash attempt {attempt} ended '{outcome[0]}' "
            f"(rc={outcome[1]}); retrying with more notes")
        count *= 2
    if outcome is None or outcome[0] != "killed":
        checks.add("crash_manifest_pending", False,
                   f"could not terminate mid-archive in 3 attempts "
                   f"(last outcome: {outcome})")
        return
    log(f"crash child terminated mid-archive (exitcode {outcome[1]})")

    ours = sorted(snapshot_manifests(manifest_dir) - before,
                  key=lambda p: p.stat().st_mtime)
    if not ours:
        checks.add("crash_manifest_pending", False,
                   "no manifest appeared for the killed batch")
        return
    manifest = json.loads(ours[-1].read_text(encoding="utf-8"))

    # --- pending manifest consistency -------------------------------------
    problems = []
    if manifest.get("state") != "pending":
        problems.append(f"state={manifest.get('state')!r}, expected 'pending'")
    entries = manifest.get("entries", [])
    if len(entries) != count:
        problems.append(f"{len(entries)} entries != {count} planned")
    for entry in entries:
        if not (entry.get("from") and entry.get("to") and entry.get("hash")):
            problems.append(f"incomplete entry: {entry}")
            break

    def entry_paths(entry):
        return (vault_path(vault, str(entry["from"])),
                vault_path(vault, str(entry["to"])))

    try:
        moved = [e for e in entries if entry_paths(e)[1].exists()]
    except ValueError as error:
        checks.add("crash_manifest_pending", False,
                   f"unsafe manifest entry: {error}")
        return
    if not moved:
        problems.append("no entries had been moved at kill time (not mid-run)")
    checks.add("crash_manifest_pending", not problems,
               (f"manifest {manifest.get('batch_id')} state="
                f"{manifest.get('state')!r}, {len(entries)} entries name every "
                f"planned move; {len(moved)} were moved before the kill")
               if not problems else "; ".join(problems))

    # --- no dual existence (each move is one os.replace) -------------------
    try:
        dual = [e["from"] for e in entries
                if entry_paths(e)[0].exists() and entry_paths(e)[1].exists()]
    except ValueError as error:
        dual = [str(error)]
    checks.add("crash_no_dual_existence", not dual,
               (f"none of the {len(entries)} entries exists at both source "
                f"and archive destination") if not dual
               else f"dual existence: {dual[:5]}")

    # --- restore rolls back every moved entry ------------------------------
    # Let any lock file the killed child held age past stale_lock_seconds so
    # the gateway's own stale rotation (core/locking.py:92) retires it; the
    # restore below then acquires through the normal path.
    time.sleep(STALE_SETTLE)
    payload = dispatch("restore", {"batch_id": manifest["batch_id"],
                                   "dry_run": False}, registry)
    if payload.get("isError"):
        checks.add("crash_restore_rollback", False,
                   f"restore failed: {payload['error']}")
        return
    problems = []
    if payload["restored"] != len(moved):
        problems.append(f"restored {payload['restored']} != moved {len(moved)}")
    try:
        for entry in moved:
            src, dst = entry_paths(entry)
            if not src.exists():
                problems.append(f"source not restored: {entry['from']}")
            if dst.exists():
                problems.append(f"archive copy not removed: {entry['to']}")
        for entry in entries:
            if entry in moved:
                continue
            if not entry_paths(entry)[0].exists():
                problems.append(
                    f"unmoved entry lost from source: {entry['from']}")
    except ValueError as error:
        problems.append(str(error))
    unexpected = [r for r in payload["results"]
                  if r["status"] not in ("restored", "skipped")
                  or (r["status"] == "skipped"
                      and r.get("reason") != "archived file missing")]
    if unexpected:
        problems.append(f"unexpected skip reasons: {unexpected[:3]}")
    checks.add("crash_restore_rollback", not problems,
               (f"restore(batch_id='{manifest['batch_id']}') moved "
                f"{payload['restored']} notes back to their source paths; "
                f"{len(entries) - len(moved)} never-moved entries untouched "
                f"at source; archive copies cleared")
               if not problems else "; ".join(problems[:6]))


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #


def main() -> int:
    t0 = time.monotonic()
    tmp = Path(tempfile.mkdtemp(prefix="sb-stress-"))
    vault = tmp / "vault"
    state = tmp / "state"
    vault.mkdir(parents=True)
    checks = Checks()
    try:
        registry, settings = build_registry(make_settings(vault, state))
        seed_vault(registry)

        reports, failures = run_concurrency_leg(vault, state, tmp)
        check_concurrency(reports, failures, checks)
        check_audit_chain(settings.audit_log, checks)
        check_no_live_locks(settings.lock_dir, checks)
        check_index_integrity(settings.rag_db, registry, checks)
        check_no_orphans(vault, reports, checks)

        run_crash_leg(vault, state, registry, checks, tmp)
        check_audit_chain(settings.audit_log, checks, name="crash_audit_chain")

        elapsed = time.monotonic() - t0
        checks.add("time_budget", elapsed <= 180.0,
                   f"total wall time {elapsed:.1f}s (budget 180s)")
    except Exception:  # noqa: BLE001 - surface any harness bug as failed checks
        traceback.print_exc(file=sys.stderr)
        if not checks.items:
            checks.add("harness", False, "crashed before any check ran")
    finally:
        print(json.dumps({"checks": checks.items}), flush=True)
        if checks.all_ok:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            log(f"keeping temp dir for inspection: {tmp}")
    return 0 if checks.all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
