"""Packaging smoke test for secondbrain-mcp.

Exercises the artifact a user actually installs, not the source checkout, so
"the wheel installs and the server answers" stops being an assumption:

  1. ``uv build`` produces a wheel in ``dist/``.
  2. A throwaway venv in a temp directory is created with ``uv venv`` and the
     wheel installed with ``uv pip install`` (dependencies resolve from PyPI;
     when the direct connection fails the subprocess is retried once through
     PROXY_URL — an explicitly configured proxy wins, else the local SakuraCat
     port — scoped to that subprocess only).
  3. The fresh venv's python imports ``secondbrain_mcp.adapters.mcp_stdio``.
  4. The stdio server is launched against a temp *copy* of ``demo-vault``
     (``SB_RAG_SEMANTIC=0``); JSON-RPC ``initialize`` + ``tools/list`` must
     report exactly 14 tools including ``note_read``, and one read-only
     ``tools/call`` (``note_read`` on a demo note) must answer with a result
     and no ``isError``.
  5. The last stdout line is ``{"checks": [...]}``; exit code 0 only when
     every check passed. Wall-clock budget ~3 minutes.

Run from the workspace root with the project venv's python, e.g.::

    secondbrain-mcp/.venv/Scripts/python.exe secondbrain-mcp/packaging/smoke.py

The script is cwd-independent: every path is anchored to this file's location.
Progress goes to stderr so stdout carries only the final JSON line.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_VAULT = REPO_ROOT / "demo-vault"
# PyPI retry proxy: an explicitly configured proxy wins; the fallback is the
# local SakuraCat port (12450). The old hardcode pointed at 7897 — the vortex
# helper's port, which truncates TLS to several hosts and was never a proxy
# this machine could rely on.
PROXY_URL = (
    os.environ.get("HTTPS_PROXY")
    or os.environ.get("HTTP_PROXY")
    or "http://127.0.0.1:12450"
)
# Stop before the 3-minute ceiling so the final JSON line always gets printed.
BUDGET_SECONDS = 170.0
BUILD_TIMEOUT = 90.0
VENV_TIMEOUT = 45.0
INSTALL_TIMEOUT = 100.0
IMPORT_TIMEOUT = 30.0
SERVER_TIMEOUT = 30.0
EXPECTED_TOOL_COUNT = 15
# Read-only tools/call probe target inside the demo-vault copy.
SMOKE_NOTE = "10_Notes/watering-schedule.md"

_start = time.monotonic()
_checks: list[dict] = []


def _remaining() -> float:
    return BUDGET_SECONDS - (time.monotonic() - _start)


def _record(name: str, ok: bool, detail: str) -> None:
    _checks.append({"check": name, "ok": bool(ok), "detail": str(detail)[:1000]})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", file=sys.stderr)


def _skip_rest(names: list[str], reason: str) -> None:
    for name in names:
        _record(name, False, f"not run: {reason}")


def _child_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for child processes.

    PYTHONPATH and VIRTUAL_ENV are stripped so the import check proves the
    wheel's contents rather than the source checkout sitting next to it.
    """
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper() not in ("PYTHONPATH", "VIRTUAL_ENV")
    }
    if extra:
        env.update(extra)
    return env


def _run(argv: list[str], *, cwd: Path | None = None, env: dict | None = None,
         timeout: float = 60.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            argv,
            cwd=str(cwd) if cwd else None,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=max(1.0, timeout),
            check=False,  # the caller branches on the returned exit code
        )
    except subprocess.TimeoutExpired as error:
        return 124, f"timeout after {error.timeout:.0f}s: {' '.join(map(str, argv))}"
    output = ((proc.stdout or "") + (proc.stderr or "")).strip()
    return proc.returncode, output


def _run_network(argv: list[str], *, cwd: Path | None = None,
                 timeout: float = 60.0) -> tuple[int, str, bool]:
    """Run a PyPI-touching command; retry once through the local proxy.

    The proxy variables exist only in the retry subprocess's environment and
    are never persisted anywhere.
    """
    env = _child_env()
    first_timeout = max(5.0, min(timeout * 0.6, _remaining() - 5.0))
    rc, out = _run(argv, cwd=cwd, env=env, timeout=first_timeout)
    if rc == 0:
        return 0, out, False
    retry_timeout = max(5.0, min(timeout, _remaining() - 5.0))
    if retry_timeout < 5.0:
        return rc, out + " | no budget left for a proxy retry", False
    proxied = dict(env)
    proxied["HTTP_PROXY"] = PROXY_URL
    proxied["HTTPS_PROXY"] = PROXY_URL
    rc2, out2 = _run(argv, cwd=cwd, env=proxied, timeout=retry_timeout)
    return rc2, out2 or out, True


class ServerDied(Exception):
    """The stdio server closed its stdout before answering."""


class _LineClient:
    """Newline-delimited JSON-RPC client with a per-request timeout.

    A reader thread feeds a queue because ``readline()`` on the pipe blocks
    forever and the whole script must stay inside its time budget.
    """

    def __init__(self, process: subprocess.Popen):
        self.process = process
        self._lines: queue.Queue = queue.Queue()
        self.junk: list[str] = []
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def request(self, payload: dict, timeout: float) -> dict:
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        deadline = time.monotonic() + max(1.0, timeout)
        # Tolerate a stray non-JSON banner line; the response itself must parse.
        for _ in range(6):
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"no response within {timeout:.0f}s")
            try:
                line = self._lines.get(timeout=left)
            except queue.Empty:
                raise TimeoutError(f"no response within {timeout:.0f}s") from None
            if line is None:
                raise ServerDied("server closed its stdout")
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                self.junk.append(line.strip()[:200])
        raise TimeoutError("too many non-JSON lines from server")

    def notify(self, payload: dict) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

    def close(self) -> str:
        """Shut down; return the trailing stderr text for failure details."""
        try:
            if self.process.stdin:
                self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        stderr = ""
        if self.process.stderr:
            try:
                stderr = self.process.stderr.read() or ""
            except OSError:
                stderr = ""
        return stderr[-2000:]


def _wheel_build(uv: str) -> Path | None:
    rc, out, proxied = _run_network(
        [uv, "build", "--wheel"], cwd=REPO_ROOT, timeout=BUILD_TIMEOUT
    )
    dist = REPO_ROOT / "dist"
    wheels = (
        sorted(dist.glob("*.whl"), key=lambda p: p.stat().st_mtime, reverse=True)
        if dist.is_dir()
        else []
    )
    if rc == 0 and wheels:
        wheel = wheels[0]
        _record(
            "wheel_build",
            True,
            f"uv build --wheel rc=0 -> dist/{wheel.name} (proxy_retry={proxied})",
        )
        return wheel
    _record(
        "wheel_build",
        False,
        f"uv build --wheel rc={rc} (proxy_retry={proxied}); output tail: {out[-400:]}",
    )
    return None


def _create_venv(uv: str, venv_dir: Path) -> Path | None:
    base_python = getattr(sys, "base_executable", None) or sys.executable
    rc, out = _run(
        [uv, "venv", "--python", base_python, str(venv_dir)],
        timeout=max(5.0, min(VENV_TIMEOUT, _remaining() - 5.0)),
    )
    venv_python = venv_dir / (
        "Scripts/python.exe" if os.name == "nt" else "bin/python"
    )
    if rc == 0 and venv_python.exists():
        _record("venv_create", True, f"uv venv at {venv_dir} (python={base_python})")
        return venv_python
    _record(
        "venv_create",
        False,
        f"uv venv rc={rc}; venv python exists={venv_python.exists()}; output tail: {out[-400:]}",
    )
    return None


def _install_wheel(uv: str, venv_python: Path, wheel: Path) -> bool:
    rc, out, proxied = _run_network(
        [uv, "pip", "install", "--python", str(venv_python), str(wheel)],
        timeout=INSTALL_TIMEOUT,
    )
    if rc == 0:
        _record(
            "wheel_install",
            True,
            f"installed {wheel.name} into temp venv (proxy_retry={proxied})",
        )
        return True
    _record(
        "wheel_install",
        False,
        f"uv pip install rc={rc} (proxy_retry={proxied}); output tail: {out[-400:]}",
    )
    return False


def _import_check(venv_python: Path) -> bool:
    code = (
        "import secondbrain_mcp.adapters.mcp_stdio as m;"
        " import os; print(os.path.dirname(m.__file__))"
    )
    rc, out = _run(
        [str(venv_python), "-c", code],
        env=_child_env({"PYTHONIOENCODING": "utf-8"}),
        timeout=max(5.0, min(IMPORT_TIMEOUT, _remaining() - 5.0)),
    )
    inside_venv = str(venv_python.parent.parent).lower() in out.lower()
    if rc == 0 and inside_venv:
        _record("import_adapter", True, f"module loaded from {out.strip()}")
        return True
    _record(
        "import_adapter",
        False,
        f"rc={rc}; loaded from venv={inside_venv}; output: {out[-400:]}",
    )
    return False


def _server_checks(venv_python: Path, workdir: Path) -> None:
    vault_copy = workdir / "demo-vault-copy"
    shutil.copytree(DEMO_VAULT, vault_copy)
    env = _child_env(
        {
            "SB_VAULT_ROOT": str(vault_copy),
            "SB_STATE_ROOT": str(workdir / "state"),
            "SB_RAG_SEMANTIC": "0",
            "SB_AGENT_LABEL": "packaging-smoke",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
        }
    )
    process = subprocess.Popen(
        [str(venv_python), "-m", "secondbrain_mcp.adapters.mcp_stdio"],
        cwd=str(workdir),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    client = _LineClient(process)
    try:
        # --- initialize -------------------------------------------------
        try:
            initialized = client.request(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "clientInfo": {"name": "packaging-smoke", "version": "0"},
                    },
                },
                timeout=max(5.0, min(SERVER_TIMEOUT, _remaining() - 5.0)),
            )
        except (TimeoutError, ServerDied) as error:
            stderr = client.close()
            _record(
                "server_initialize",
                False,
                f"{type(error).__name__}: {error}; junk={client.junk}; stderr tail: {stderr[-400:]}",
            )
            _skip_rest(
                ["tools_list", "tools_call_note_read"],
                "server never answered initialize",
            )
            return
        server_name = initialized.get("result", {}).get("serverInfo", {}).get("name")
        if "result" not in initialized:
            _record(
                "server_initialize",
                False,
                f"no result in initialize response: {json.dumps(initialized)[:300]}",
            )
            _skip_rest(["tools_list", "tools_call_note_read"], "initialize failed")
            return
        _record(
            "server_initialize",
            True,
            f"initialize ok, serverInfo.name={server_name!r}",
        )

        # --- tools/list -------------------------------------------------
        client.notify({"jsonrpc": "2.0", "method": "notifications/initialized"})
        try:
            listing = client.request(
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                timeout=max(5.0, min(SERVER_TIMEOUT, _remaining() - 5.0)),
            )
        except (TimeoutError, ServerDied) as error:
            stderr = client.close()
            _record(
                "tools_list",
                False,
                f"{type(error).__name__}: {error}; junk={client.junk}; stderr tail: {stderr[-400:]}",
            )
            _skip_rest(["tools_call_note_read"], "tools/list never answered")
            return
        tools = listing.get("result", {}).get("tools", [])
        names = sorted(tool.get("name", "") for tool in tools)
        count_ok = len(tools) == EXPECTED_TOOL_COUNT
        note_read_ok = "note_read" in names
        ok = count_ok and note_read_ok and "result" in listing
        detail = (
            f"{len(tools)}/{EXPECTED_TOOL_COUNT} tools, "
            f"note_read={'present' if note_read_ok else 'MISSING'}: {names}"
        )
        _record("tools_list", ok, detail)

        # --- tools/call: one read-only probe -----------------------------
        # Listing the surface proves it exists; only a call proves the wheel
        # actually executes a tool. note_read on a demo note is read-only, so
        # the smoke never mutates the vault copy.
        try:
            called = client.request(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "note_read", "arguments": {"note": SMOKE_NOTE}},
                },
                timeout=max(5.0, min(SERVER_TIMEOUT, _remaining() - 5.0)),
            )
        except (TimeoutError, ServerDied) as error:
            stderr = client.close()
            _record(
                "tools_call_note_read",
                False,
                f"{type(error).__name__}: {error}; junk={client.junk}; stderr tail: {stderr[-400:]}",
            )
            return
        call_result = called.get("result") or {}
        ok = "result" in called and call_result.get("isError") is not True
        content = call_result.get("content") or []
        first_text = str(content[0].get("text", ""))[:200] if content else ""
        _record(
            "tools_call_note_read",
            ok,
            f"note_read({SMOKE_NOTE}) isError={call_result.get('isError')}; "
            f"content[0]: {first_text!r}",
        )
    finally:
        client.close()


def main() -> int:
    uv = shutil.which("uv")
    if uv is None:
        _record("wheel_build", False, "uv executable not found on PATH")
        _skip_rest(
            ["venv_create", "wheel_install", "import_adapter",
             "server_initialize", "tools_list", "tools_call_note_read"],
            "uv missing",
        )
    else:
        wheel = _wheel_build(uv)
        if wheel is None:
            _skip_rest(
                ["venv_create", "wheel_install", "import_adapter",
                 "server_initialize", "tools_list", "tools_call_note_read"],
                "wheel build failed",
            )
        else:
            try:
                with tempfile.TemporaryDirectory(
                    prefix="secondbrain-smoke-", ignore_cleanup_errors=True
                ) as tmp:
                    workdir = Path(tmp)
                    venv_python = _create_venv(uv, workdir / "venv")
                    if venv_python is None:
                        _skip_rest(
                            ["wheel_install", "import_adapter", "server_initialize",
                             "tools_list", "tools_call_note_read"],
                            "venv creation failed",
                        )
                    elif not _install_wheel(uv, venv_python, wheel):
                        _skip_rest(
                            ["import_adapter", "server_initialize",
                             "tools_list", "tools_call_note_read"],
                            "wheel install failed",
                        )
                    elif not _import_check(venv_python):
                        _skip_rest(
                            ["server_initialize", "tools_list", "tools_call_note_read"],
                            "import check failed",
                        )
                    else:
                        _server_checks(venv_python, workdir / "run")
            except Exception as error:  # noqa: BLE001 - the JSON contract must
                # survive any surprise so a failure is always machine-readable.
                _record("unexpected_error", False, f"{type(error).__name__}: {error}")
    # Progress went to stderr; this is the one stdout line a caller parses.
    print(json.dumps({"checks": _checks}, ensure_ascii=True))
    all_ok = all(check["ok"] for check in _checks)
    elapsed = time.monotonic() - _start
    print(f"smoke: {'PASS' if all_ok else 'FAIL'} in {elapsed:.1f}s", file=sys.stderr)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
