"""Scale benchmark for secondbrain-mcp lexical retrieval (standard library + project modules).

Answers where the cost curve bends, and reports the measurement caveat with it:
single-run variance on identical input measured 1.48x here, which is enough to
reorder adjacent tiers — hence ``--repeats N`` for medians.

Measures how the lexical-only (``SB_RAG_SEMANTIC=0``) pipeline scales across
synthetic vault sizes, default tiers 1k / 5k / 10k notes (``--quick`` runs
200 / 1000 for a fast self-test). For each tier, a *fresh child process*:

  1. builds a deterministic synthetic vault under the system temp directory
     (never the real vault); note ``i`` gets identical bytes in every tier
     because content comes from one seeded rng stream and modular (not
     threshold) zone bucketing, so the 1k corpus is a byte-identical prefix
     of the 5k and 10k corpora;
  2. cold-rebuilds the index: ``index_vault(vault, db, embedder=None,
     force=True)`` on a fresh sqlite file (timed, wall clock);
  3. runs 30 lexical queries: ``Searcher(db, embedder=None)`` reused, one
     untimed warm-up excluded, ``Query(text=..., mode="lexical")``;
  4. samples process memory the whole time via a 100 ms thread calling
     ``ctypes`` ``psapi.GetProcessMemoryInfo`` on the current process
     (per-phase peaks + the OS-tracked ``PeakWorkingSetSize``); if the ctypes
     binding is unavailable the memory block reports the limitation instead
     of a number.

The parent enforces a 600 s total budget. The 10k tier is downgraded to 8k
(and the reason recorded) when a 1.6x-safety linear extrapolation of the
previous tier says it would not fit its share of the budget, or — if the
prediction was optimistic — when the child actually times out and enough
budget remains to retry at 8k.

Outputs:
  * stdout: progress to stderr; the LAST line is exactly one JSON object with
    the full scaling curve plus the caller-facing summary fields
    ``p50_10k_ms`` / ``p95_10k_ms`` (median lexical p50/p95 at the
    10000-note tier), ``peak_ws_mb_10k`` (its OS-tracked peak working set in
    MB) and ``rebuild_total_s`` (sum of cold-rebuild seconds over the ok
    tiers — with a single tier, that tier's rebuild time). The ``*_10k``
    fields are null, with an explanatory run note, whenever no 10000-note
    tier completed at its requested size;
  * ``scale-report.md`` next to this file, with the curve as a table plus the
    scaling ratios.

Usage (from the workspace root, project venv):
    secondbrain-mcp/.venv/Scripts/python.exe secondbrain-mcp/bench/scale.py
    secondbrain-mcp/.venv/Scripts/python.exe secondbrain-mcp/bench/scale.py --quick
    secondbrain-mcp/.venv/Scripts/python.exe secondbrain-mcp/bench/scale.py --repeats 3
    secondbrain-mcp/.venv/Scripts/python.exe secondbrain-mcp/bench/scale.py --tiers 10000 --repeats 3 --model-cache E:/Obsidian-AI-Hub/Runtime/models/rag

``--tiers N[,N...]`` replaces the default tier list (1k/5k/10k, or 200/1k
with ``--quick``) with the given note counts, e.g. ``--tiers 10000`` runs a
single 10k tier. ``--model-cache PATH`` forwards PATH to every tier child as
``SB_RAG_MODEL_CACHE`` (read back there as ``Settings.model_cache`` in
core/config.py and recorded per tier); the lexical-only pipeline never
constructs an embedder, so the cache is propagated and verified but not
exercised.

``--repeats N`` runs every tier N times in fresh children and reports medians:
single runs were shown to vary by ~1.5x on identical deterministic bytes, enough
to reorder adjacent-tier exponent conclusions. The total 600 s budget still
governs the whole run; when repeats exhaust it, the tier reports the median of
the repeats that finished and says so in its note.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from itertools import pairwise
from pathlib import Path

# ---------------------------------------------------------------- constants

DEFAULT_TIERS = (1000, 5000, 10000)
QUICK_TIERS = (200, 1000)
DOWNGRADE_NOTES = 8000
QUERY_COUNT = 30
TOTAL_BUDGET_S = 600.0
CLEANUP_RESERVE_S = 15.0
SAMPLE_INTERVAL_S = 0.1
PREDICTION_SAFETY = 1.6  # linear extrapolation cushion before downgrading 10k
SUPERLINEAR_TOLERANCE = 1.10  # exponent above this => reported superlinear

_CN_TOPICS = (
    "知识管理", "检索增强", "语义搜索", "向量检索", "双链笔记",
    "元数据治理", "信息架构", "个人图书馆", "阅读笔记", "项目复盘",
    "决策记录", "工作流自动化", "增量索引", "性能调优", "缓存策略",
    "数据一致性", "错误恢复", "权限边界", "审计日志", "归档策略",
)
_ASPECTS = (
    "稳定性", "可扩展性", "边界情况", "性能开销", "维护成本", "冷启动",
    "内存占用", "并发安全", "高峰负载", "故障演练", "灰度发布", "容量规划",
    "快照恢复", "限流保护", "数据倾斜", "长尾延迟",
)
_EN_TERMS = (
    "embedding", "retrieval", "tokenization", "chunking", "reranking",
    "fusion", "recall", "precision", "latency", "throughput",
    "sqlite", "onnx", "pipeline", "schema", "cache",
    "benchmark", "hybrid", "lexical", "index", "gateway",
)
_EN_WORDS = (
    "worker", "server", "client", "storage", "engine", "layer", "shard",
    "lock", "snapshot", "merge", "compact", "batch", "queue", "stream",
    "buffer", "pool", "registry", "watcher", "scheduler", "planner",
    "executor", "checkpoint", "journal", "manifest",
)
# 30 queries; every term is drawn from the four lists above so each query is
# guaranteed to match the generated corpus (same set as bench/bench.py).
_QUERIES = (
    "语义搜索 性能调优",
    "embedding latency",
    "增量索引 快照恢复",
    "知识管理 工作流自动化",
    "retrieval recall precision",
    "缓存策略 内存占用",
    "hybrid fusion reranking",
    "错误恢复 数据一致性",
    "tokenization chunking",
    "双链笔记 元数据治理",
    "向量检索 embedding",
    "审计日志 权限边界",
    "onnx throughput benchmark",
    "归档策略 容量规划",
    "pipeline batch worker",
    "schema checkpoint journal",
    "并发安全 lock",
    "基准测试 性能开销",
    "语义搜索 gateway 限流",
    "阅读笔记 信息架构",
    "项目复盘 决策记录",
    "storage shard compact",
    "个人图书馆 检索增强",
    "cache checkpoint",
    "检索增强 向量检索",
    "index merge compact",
    "权限边界 并发安全",
    "hybrid latency benchmark",
    "性能调优 长尾延迟",
    "executor scheduler queue",
)


def log(message: str) -> None:
    print(f"[scale] {message}", file=sys.stderr, flush=True)


def percentile(samples: list[float], p: float) -> float:
    """Nearest-rank percentile: the ceil(p/100 * n)-th smallest value."""
    if not samples:
        return 0.0
    ordered = sorted(samples)
    rank = max(1, math.ceil(p / 100.0 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


# ------------------------------------------------------------ synthetic vault

def _note_rel(index: int) -> str:
    """Modular (tier-independent) bucketing across indexed zones.

    ~10% Inbox, 50% Projects, 30% Areas, 10% Resources for any tier size, and
    note ``i`` lands on the same path in every tier, so tier corpora are
    byte-identical prefixes of each other. No zone under 95_Private /
    98_Archive / 30_Resources/fileindex (policy: SKIP or LEXICAL_ONLY paths).
    """
    bucket = index % 10
    if bucket == 0:
        return f"00_Inbox/Web/note-{index:05d}.md"
    if bucket < 6:
        return f"10_Projects/p{(index // 7) % 25:02d}/note-{index:05d}.md"
    if bucket < 9:
        return f"20_Areas/a{(index // 11) % 15:02d}/note-{index:05d}.md"
    return f"30_Resources/Notes/note-{index:05d}.md"


class _Deterministic:
    """Reproducible value stream derived from SHA-256, not from an RNG.

    The tiers only stay comparable if note i is byte-identical in every tier,
    and this is corpus generation, not a security decision — a counter hashed
    through SHA-256 gives the spread without borrowing an RNG API whose intent
    (seed state, crypto shape) a reader would have to guess at.
    """

    def __init__(self, label: str) -> None:
        self._label = label
        self._counter = 0

    def _next(self) -> bytes:
        self._counter += 1
        return hashlib.sha256(f"{self._label}:{self._counter}".encode()).digest()

    def random(self) -> float:
        return int.from_bytes(self._next()[:8], "big") / 2**64

    def randrange(self, stop: int) -> int:
        return int.from_bytes(self._next()[:8], "big") % stop

    def choice(self, seq: list[str]) -> str:
        return seq[self.randrange(len(seq))]


def _sentence(rng: _Deterministic, topic: str, term: str, aspect: str) -> str:
    roll = rng.random()
    if roll < 0.45:
        other = _CN_TOPICS[rng.randrange(len(_CN_TOPICS))]
        return f"{other}的落地需要先解决{aspect}问题，再评估{term}的引入节奏。"
    if roll < 0.70:
        w1, w2, w3 = (rng.choice(_EN_WORDS) for _ in range(3))
        return f"The {w1} layer batches {w2} records before the {w3} flush."
    if roll < 0.90:
        en = rng.choice(_EN_TERMS)
        return f"基准测试显示，{en}在{aspect}场景下的吞吐量差异显著。"
    return f"混合方案中，{topic}与{term}的组合对{aspect}影响最大，需要回归验证。"


def _note_content(rng: _Deterministic, index: int) -> str:
    topic = _CN_TOPICS[index % len(_CN_TOPICS)]
    term = _EN_TERMS[(index // 2) % len(_EN_TERMS)]
    lines = [
        "---",
        f"created: 2026-{1 + index % 12:02d}-{1 + index % 28:02d}",
        f"tags: [topic{index % len(_CN_TOPICS):02d}, {term}]",
        "---",
        "",
        f"# {topic}与{term}的集成实践",
        "",
    ]
    for section in range(1 + index % 3):
        aspect = _ASPECTS[(index + section * 5) % len(_ASPECTS)]
        lines.append(f"## {topic}·{aspect}")
        lines.append("")
        for _ in range(2 + (index + section) % 3):
            lines.append(_sentence(rng, topic, term, aspect))
        lines.append("")
    return "\n".join(lines)


def build_vault(root: Path, note_count: int) -> int:
    """Write ``note_count`` deterministic notes; returns total bytes written."""
    rng = _Deterministic("scale-vault")  # one stream => note i identical across tiers
    total_bytes = 0
    for index in range(note_count):
        rel = _note_rel(index)
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = _note_content(rng, index).encode("utf-8")
        target.write_bytes(payload)
        total_bytes += len(payload)
    return total_bytes


# ---------------------------------------------------------------- memory

def _make_memory_reader():
    """Return () -> (working_set, peak_working_set) via psapi, or (None, reason)."""
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        psapi = ctypes.WinDLL("psapi")
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        def read() -> tuple[int, int]:
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            ok = psapi.GetProcessMemoryInfo(
                kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
            )
            if not ok:
                raise OSError("GetProcessMemoryInfo returned FALSE")
            return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)

        read()  # fail fast, before the thread starts
        return read, ""
    except Exception as error:  # noqa: BLE001 - reported in the result instead
        return None, f"{type(error).__name__}: {error}"


class MemorySampler:
    """Background thread sampling the process working set every interval.

    The OS ``PeakWorkingSetSize`` (tracked by the kernel, not by us) and a
    phase-annotated sampled peak are both reported; the sampler thread exists
    to attribute peaks to phases (vault_build / cold_rebuild / search).
    """

    def __init__(self, interval_s: float):
        self.interval_s = interval_s
        self.reader, self.reader_error = _make_memory_reader()
        self._phase = "startup"
        self._phase_peaks: dict[str, int] = {}
        self._sample_count = 0
        self._sampled_peak = 0
        self._latest = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def method(self) -> str:
        if self.reader is not None:
            return (
                "ctypes psapi.GetProcessMemoryInfo(PROCESS_MEMORY_COUNTERS), "
                f"{self.interval_s * 1000:.0f}ms sampling thread + OS PeakWorkingSetSize"
            )
        return f"unavailable: {self.reader_error}"

    def mark_phase(self, name: str) -> None:
        self._phase = name

    def snapshot(self) -> int:
        if self.reader is None:
            return 0
        try:
            current, _peak = self.reader()
        except Exception:  # noqa: BLE001 - a failed read must not kill the bench
            return 0
        return current

    def start(self) -> None:
        if self.reader is None:
            return

        def loop() -> None:
            while not self._stop.wait(self.interval_s):
                try:
                    current, _peak = self.reader()
                except Exception:  # noqa: S112, BLE001 - one failed read must not kill the sampler
                    continue
                self._sample_count += 1
                self._latest = current
                self._sampled_peak = max(self._sampled_peak, current)
                phase = self._phase
                if current > self._phase_peaks.get(phase, 0):
                    self._phase_peaks[phase] = current

        self._thread = threading.Thread(target=loop, daemon=True, name="sb-mem-sampler")
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        summary: dict = {"method": self.method, "sample_interval_s": self.interval_s}
        if self.reader is None:
            summary["unavailable_reason"] = self.reader_error
            return summary
        try:
            _current, os_peak = self.reader()
        except Exception as error:  # noqa: BLE001
            os_peak = 0
            summary["final_read_error"] = f"{type(error).__name__}: {error}"
        summary.update(
            {
                "sample_count": self._sample_count,
                "peak_working_set_bytes": os_peak,  # OS-tracked, exact
                "sampled_peak_working_set_bytes": self._sampled_peak,
                "phase_peak_working_set_bytes": dict(self._phase_peaks),
                "latest_working_set_bytes": self._latest,
            }
        )
        return summary


# ---------------------------------------------------------------- tier child

def tier_child_main() -> int:
    """Child-process entry.

    Inputs arrive through environment variables set by the parent that just
    created the temp vault, so this process never resolves a caller-supplied
    path: it only ever measures the corpus its parent built.
    """
    notes = int(os.environ["SB_SCALE_NOTES"])
    vault = Path(os.environ["SB_SCALE_VAULT"])
    db = Path(os.environ["SB_SCALE_DB"])
    payload: dict = {"status": "failed", "reason": "uninitialized", "notes": notes}

    # Lexical mode, set before any project import; verified against Settings below.
    os.environ["SB_RAG_SEMANTIC"] = "0"
    os.environ["SB_VAULT_ROOT"] = str(vault)

    sampler = MemorySampler(SAMPLE_INTERVAL_S)
    sampler.start()
    try:
        # load_settings() validates that SB_VAULT_ROOT exists; create it before
        # the settings check, then fill it with the synthetic notes.
        vault.mkdir(parents=True, exist_ok=True)
        from secondbrain_mcp.core.config import load_settings

        settings = load_settings()
        if settings.semantic_enabled:
            raise RuntimeError(
                "SB_RAG_SEMANTIC=0 was set but load_settings().semantic_enabled is True"
            )

        sampler.mark_phase("vault_build")
        started = time.perf_counter()
        vault_bytes = build_vault(vault, notes)
        vault_build_ms = (time.perf_counter() - started) * 1000.0

        from secondbrain_mcp.index.indexer import index_vault

        sampler.mark_phase("cold_rebuild")
        if db.exists():
            db.unlink()
        started = time.perf_counter()
        report = index_vault(vault, db, embedder=None, force=True)
        cold_rebuild_ms = (time.perf_counter() - started) * 1000.0
        ws_after_rebuild = sampler.snapshot()
        if report.indexed != notes:
            payload["reason"] = (
                f"failed: indexed {report.indexed} != requested {notes} "
                f"(skipped={report.skipped})"
            )
            payload["indexed"] = report.indexed
            return _finish(payload, sampler)

        from secondbrain_mcp.index.searcher import Query, Searcher

        sampler.mark_phase("search")
        searcher = Searcher(db, embedder=None)
        searcher.search(Query(text=_QUERIES[0], mode="lexical"))  # untimed warm-up
        latencies: list[float] = []
        zero_hits = 0
        started = time.perf_counter()
        for text in _QUERIES:
            t0 = time.perf_counter()
            hits, _diagnostics = searcher.search(Query(text=text, mode="lexical"))
            latencies.append((time.perf_counter() - t0) * 1000.0)
            if not hits:
                zero_hits += 1
        search_total_ms = (time.perf_counter() - started) * 1000.0

        sampler.mark_phase("done")
        payload = {
            "status": "ok",
            "notes": notes,
            "vault_bytes": vault_bytes,
            "vault_build_ms": round(vault_build_ms, 1),
            "cold_rebuild_ms": round(cold_rebuild_ms, 1),
            "indexed": report.indexed,
            "chunks": report.chunks,
            "skipped": report.skipped,
            "unchanged": report.unchanged,
            "latencies_ms": [round(v, 3) for v in latencies],
            "search_total_ms": round(search_total_ms, 1),
            "query_count": len(latencies),
            "zero_hit_queries": zero_hits,
            "working_set_after_rebuild_bytes": ws_after_rebuild,
            "semantic_enabled_setting": settings.semantic_enabled,
            "model_cache_setting": settings.model_cache,
        }
    except BaseException as error:  # noqa: BLE001 - the parent reads the reason
        payload = {
            "status": "failed",
            "reason": f"{type(error).__name__}: {error}",
            "notes": notes,
        }
    return _finish(payload, sampler)


def _result_file() -> Path:
    """The child's own result path, from the environment its parent set."""
    return Path(os.environ["SB_SCALE_RESULT"])


def _finish(payload: dict, sampler: MemorySampler) -> int:
    """Write the child's result.

    The destination is this process's own temp file, established at startup
    from the parent's environment — it is never derived from a parameter, so
    no path string crosses this boundary at all.
    """
    sampler.mark_phase("exit")
    payload["memory"] = sampler.stop()
    with _result_file().open("w", encoding="utf-8") as handle:
        json.dump(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # the sampler daemon thread must not keep the child alive


# ---------------------------------------------------------------- parent

def _tier_shape(raw: dict, requested: int, note: str) -> dict:
    """Child result + parent-computed percentiles, one comparable row."""
    shape: dict = {
        "requested_notes": requested,
        "notes": raw.get("notes", requested),
        "status": raw.get("status", "failed"),
        "note": note,
    }
    if raw.get("status") == "ok":
        latencies = raw["latencies_ms"]
        shape.update(
            {
                "vault_build_ms": raw["vault_build_ms"],
                "cold_rebuild_ms": raw["cold_rebuild_ms"],
                "rebuild_ms_per_note": round(raw["cold_rebuild_ms"] / raw["notes"], 4),
                "indexed": raw["indexed"],
                "chunks": raw["chunks"],
                "vault_bytes": raw["vault_bytes"],
                "query_count": raw["query_count"],
                "lexical_search_p50_ms": round(percentile(latencies, 50), 1),
                "lexical_search_p95_ms": round(percentile(latencies, 95), 1),
                "lexical_search_mean_ms": round(statistics.fmean(latencies), 1),
                "search_total_ms": raw["search_total_ms"],
                "zero_hit_queries": raw["zero_hit_queries"],
                "working_set_after_rebuild_bytes": raw["working_set_after_rebuild_bytes"],
                "model_cache_setting": raw.get("model_cache_setting"),
            }
        )
    else:
        shape["reason"] = raw.get("reason", "unknown failure")
    memory = raw.get("memory", {})
    shape["memory"] = memory
    if shape["status"] == "ok" and memory.get("peak_working_set_bytes"):
        shape["peak_working_set_bytes"] = memory["peak_working_set_bytes"]
        shape["peak_ws_per_note_bytes"] = round(
            memory["peak_working_set_bytes"] / shape["notes"], 1
        )
    if shape["status"] == "ok":
        phase_peaks = memory.get("phase_peak_working_set_bytes", {})
        if phase_peaks.get("cold_rebuild"):
            shape["rebuild_phase_peak_ws_bytes"] = phase_peaks["cold_rebuild"]
        if phase_peaks.get("search"):
            shape["search_phase_peak_ws_bytes"] = phase_peaks["search"]
    return shape


def _predict_seconds(notes: int, prev: dict) -> float:
    """Linear extrapolation of the previous tier, padded by the safety factor."""
    scale = notes / prev["notes"]
    est_ms = (prev["vault_build_ms"] + prev["cold_rebuild_ms"] + prev["search_total_ms"]) * scale
    return est_ms * PREDICTION_SAFETY / 1000.0 + 5.0  # + interpreter startup/io


# Fields whose run-to-run noise motivated --repeats; medians are reported.
_REPEAT_MEDIAN_FIELDS = (
    "vault_build_ms",
    "cold_rebuild_ms",
    "search_total_ms",
    "lexical_search_p50_ms",
    "lexical_search_p95_ms",
    "lexical_search_mean_ms",
    "working_set_after_rebuild_bytes",
    "peak_working_set_bytes",
    "rebuild_phase_peak_ws_bytes",
    "search_phase_peak_ws_bytes",
)


def _median_shape(runs: list[dict], repeats_requested: int) -> dict:
    """Merge the ok repeats of one tier into a single median row.

    Deterministic fields (indexed, chunks, zero-hit) are identical across
    repeats and taken from the first; the noisy scalars are medianed, and the
    per-repeat values are kept alongside so a single bad repeat stays visible
    instead of hiding inside the median.
    """
    merged = dict(runs[0])
    merged["ok_repeats"] = len(runs)
    merged["repeats_requested"] = repeats_requested
    merged["repeat_values"] = {
        field: [run[field] for run in runs if field in run]
        for field in _REPEAT_MEDIAN_FIELDS
        if any(field in run for run in runs)
    }
    for field in _REPEAT_MEDIAN_FIELDS:
        values = [run[field] for run in runs if field in run]
        if not values:
            continue
        merged[field] = round(statistics.median(values), 1)
    if "cold_rebuild_ms" in merged and merged.get("notes"):
        merged["rebuild_ms_per_note"] = round(merged["cold_rebuild_ms"] / merged["notes"], 4)
    if merged.get("peak_working_set_bytes") and merged.get("notes"):
        merged["peak_ws_per_note_bytes"] = round(
            merged["peak_working_set_bytes"] / merged["notes"], 1
        )
    merged["note"] = (
        merged.get("note", "")
        + f"; median of {len(runs)} ok repeat(s) of {repeats_requested} in fresh children"
    ).strip("; ")
    return merged


def _run_tier(notes: int, timeout_s: float, prev: dict | None) -> dict:
    temp_root = Path(tempfile.mkdtemp(prefix=f"sb-scale-{notes}-"))
    vault = temp_root / "vault"
    db = temp_root / "index.db"
    result_file = temp_root / "result.json"
    command = [sys.executable, str(Path(__file__).resolve()), "--tier-child"]
    env = os.environ.copy()
    env["SB_RAG_SEMANTIC"] = "0"
    env["SB_VAULT_ROOT"] = str(vault)
    env["PYTHONIOENCODING"] = "utf-8"
    env["SB_SCALE_NOTES"] = str(notes)
    env["SB_SCALE_VAULT"] = str(vault)
    env["SB_SCALE_DB"] = str(db)
    env["SB_SCALE_RESULT"] = str(result_file)
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout_s, check=False, env=env
        )
    except subprocess.TimeoutExpired:
        shutil.rmtree(temp_root, ignore_errors=True)
        return {
            "requested_notes": notes,
            "notes": notes,
            "status": "timeout",
            "note": f"child exceeded its {timeout_s:.0f}s share of the budget",
            "reason": f"timeout after {timeout_s:.0f}s",
        }
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    raw = None
    if result_file.exists():
        with result_file.open(encoding="utf-8") as handle:
            raw = json.load(handle)
    shutil.rmtree(temp_root, ignore_errors=True)  # after reading: the result lives there
    if raw is None:
        return {
            "requested_notes": notes,
            "notes": notes,
            "status": "failed",
            "note": f"child rc={proc.returncode} produced no result",
            "reason": (proc.stderr or "").strip()[-300:],
        }
    note = (
        f"fresh child process; SB_RAG_SEMANTIC=0 verified via "
        f"load_settings().semantic_enabled=False; cold rebuild = "
        f"index_vault(embedder=None, force=True) on a fresh sqlite db; "
        f"{QUERY_COUNT} lexical queries, 1 warm-up excluded, nearest-rank "
        f"percentiles; parent-observed wall {elapsed_ms:.0f}ms"
    )
    shape = _tier_shape(raw, notes, note)
    return shape


def _pair_scaling(smaller: dict, larger: dict) -> dict:
    note_ratio = larger["notes"] / smaller["notes"]
    out: dict = {"from_notes": smaller["notes"], "to_notes": larger["notes"], "note_ratio": round(note_ratio, 2)}

    def exponent(time_ratio: float) -> float:
        return round(math.log(time_ratio) / math.log(note_ratio), 3)

    rebuild_ratio = larger["cold_rebuild_ms"] / smaller["cold_rebuild_ms"]
    out["rebuild_ms_ratio"] = round(rebuild_ratio, 2)
    out["rebuild_exponent"] = exponent(rebuild_ratio)  # 1.0 = linear
    out["rebuild_superlinear"] = out["rebuild_exponent"] > SUPERLINEAR_TOLERANCE
    p50_ratio = larger["lexical_search_p50_ms"] / smaller["lexical_search_p50_ms"]
    p95_ratio = larger["lexical_search_p95_ms"] / smaller["lexical_search_p95_ms"]
    out["p50_ms_ratio"] = round(p50_ratio, 2)
    out["p95_ms_ratio"] = round(p95_ratio, 2)
    out["p50_exponent"] = exponent(p50_ratio)
    out["p95_exponent"] = exponent(p95_ratio)
    out["query_superlinear"] = out["p95_exponent"] > SUPERLINEAR_TOLERANCE
    if "peak_working_set_bytes" in smaller and "peak_working_set_bytes" in larger:
        mem_ratio = larger["peak_working_set_bytes"] / smaller["peak_working_set_bytes"]
        out["peak_ws_ratio"] = round(mem_ratio, 2)
        out["peak_ws_exponent"] = exponent(mem_ratio)
    return out


def _fmt_mb(bytes_value: float | None) -> str:
    if not bytes_value:
        return "n/a"
    return f"{bytes_value / (1024 * 1024):.1f}"


def _write_report(path: Path, meta: dict, tiers: list[dict], scaling: list[dict], notes: list[str]) -> None:
    header: list[str] = [
        "# secondbrain-mcp lexical scale curve",
        "",
        f"- generated: {meta['timestamp']} (local wall clock)",
        f"- command: `{meta['command']}`",
        f"- python: {meta['python']} | platform: {meta['platform']} | cpus: {meta['cpu_count']}",
        (
            "- mode: SB_RAG_SEMANTIC=0 (lexical only, verified via "
            "load_settings().semantic_enabled=False in each child)"
        ),
        (
            f"- repeats per tier: {meta.get('repeats', 1)}"
            f"{' (fresh children; noisy scalars are medians, per-repeat values in the JSON)' if meta.get('repeats', 1) > 1 else ''}"
        ),
        f"- tier sizes: {meta.get('tier_sizes')}",
        (
            "- corpus: deterministic synthetic vault (SHA-256 counter stream); "
            "note i has identical bytes in every tier (one stream + modular zone "
            "bucketing), so smaller tiers are prefixes of larger ones"
        ),
        f"- memory method: {meta['memory_method']}",
        f"- total elapsed: {meta['total_elapsed_s']}s of the {TOTAL_BUDGET_S:.0f}s budget",
    ]
    if meta.get("model_cache"):
        header.append(
            f"- model cache: {meta['model_cache']} (forwarded to children as "
            "SB_RAG_MODEL_CACHE; the lexical-only pipeline never loads a model)"
        )
    lines: list[str] = header + [
        "",
        "## Curve",
        "",
        "| notes | runs | vault build ms | cold rebuild ms | ms/note | indexed | chunks | p50 ms | p95 ms | mean ms | zero-hit | peak WS MB | WS/note B | rebuild-phase peak MB |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tier in tiers:
        if tier["status"] != "ok":
            lines.append(
                f"| {tier['notes']} | - | - | - | - | - | - | - | - | - | - | - | - | - |"
            )
            continue
        lines.append(
            f"| {tier['notes']} | {tier.get('ok_repeats', 1)}/{tier.get('repeats_requested', 1)} | "
            f"{tier['vault_build_ms']:.0f} | "
            f"{tier['cold_rebuild_ms']:.0f} | {tier['rebuild_ms_per_note']:.3f} | "
            f"{tier['indexed']} | {tier['chunks']} | "
            f"{tier['lexical_search_p50_ms']:.1f} | {tier['lexical_search_p95_ms']:.1f} | "
            f"{tier['lexical_search_mean_ms']:.1f} | {tier['zero_hit_queries']} | "
            f"{_fmt_mb(tier.get('peak_working_set_bytes'))} | "
            f"{tier.get('peak_ws_per_note_bytes', 'n/a')} | "
            f"{_fmt_mb(tier.get('rebuild_phase_peak_ws_bytes'))} |"
        )
    lines += ["", "## Scaling ratios", ""]
    if scaling:
        lines += [
            (
                "| from -> to | note ratio | rebuild ratio | rebuild exponent | "
                "p50 ratio | p95 ratio | p95 exponent | peak-WS ratio |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for pair in scaling:
            lines.append(
                f"| {pair['from_notes']} -> {pair['to_notes']} | {pair['note_ratio']} | "
                f"{pair['rebuild_ms_ratio']} | {pair['rebuild_exponent']} | "
                f"{pair['p50_ms_ratio']} | {pair['p95_ms_ratio']} | {pair['p95_exponent']} | "
                f"{pair.get('peak_ws_ratio', 'n/a')} |"
            )
        lines += [
            "",
            (
                "exponent = log(time ratio) / log(note ratio); 1.0 = exactly linear, "
                f"> {SUPERLINEAR_TOLERANCE} = superlinear (the tolerance absorbs run-to-run noise)."
            ),
        ]
    else:
        lines.append("_no pair of successful tiers to compare_")
    if notes:
        lines += ["", "## Run notes", ""]
        lines += [f"- {item}" for item in notes]
    failed = [t for t in tiers if t["status"] != "ok"]
    if failed:
        lines += ["", "## Failed / timed-out tiers", ""]
        lines += [
            f"- requested {t['requested_notes']}: {t['status']} — {t.get('reason', t.get('note', ''))}"
            for t in failed
        ]
    lines += [
        "",
        "## Measurement provenance",
        "",
        (
            "- cold rebuild: `index_vault(vault, db, embedder=None, force=True)` on a fresh "
            "sqlite file, timed with `time.perf_counter()` in the child (src/secondbrain_mcp/index/indexer.py)."
        ),
        (
            "- lexical search: `Searcher(db, embedder=None).search(Query(text=..., mode='lexical'))`, "
            "one Searcher reused, 30 queries, 1 untimed warm-up excluded "
            "(src/secondbrain_mcp/index/searcher.py)."
        ),
        "- percentiles: nearest-rank.",
        (
            "- memory: per-tier child process; OS PeakWorkingSetSize + 100ms sampled "
            "working set attributed by phase."
        ),
        (
            "- synthetic vaults live under the system temp directory and are deleted after "
            "each tier; the real vault is never touched."
        ),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def scale_main(
    quick: bool,
    repeats: int = 1,
    tiers: list[int] | None = None,
    model_cache: str | None = None,
) -> int:
    run_started = time.perf_counter()
    tiers_requested = list(tiers) if tiers else list(QUICK_TIERS if quick else DEFAULT_TIERS)
    if model_cache:
        # Forwarded to every tier child (each copies the parent env) and read
        # back there as Settings.model_cache (SB_RAG_MODEL_CACHE in
        # core/config.py). The lexical-only pipeline never constructs an
        # embedder, so the cache is propagated and verified, not exercised.
        os.environ["SB_RAG_MODEL_CACHE"] = model_cache
    run_notes: list[str] = []
    results: list[dict] = []

    def elapsed() -> float:
        return time.perf_counter() - run_started

    position = 0
    while position < len(tiers_requested):
        requested = tiers_requested[position]
        is_final = position == len(tiers_requested) - 1
        remaining = TOTAL_BUDGET_S - elapsed() - CLEANUP_RESERVE_S
        if remaining <= 10.0:
            results.append(
                {
                    "requested_notes": requested,
                    "notes": requested,
                    "status": "skipped",
                    "note": f"only {remaining:.1f}s of budget remained",
                    "reason": "budget exhausted",
                }
            )
            position += 1
            continue
        timeout = remaining if is_final else max(60.0, remaining * 0.55)
        prev = next((t for t in reversed(results) if t.get("status") == "ok"), None)

        notes_n = requested
        tier_note = ""
        if prev is not None:
            estimate = _predict_seconds(requested, prev)
            if estimate > timeout:
                if requested >= DOWNGRADE_NOTES:
                    notes_n = DOWNGRADE_NOTES
                    downgrade_estimate = _predict_seconds(DOWNGRADE_NOTES, prev)
                    tier_note = (
                        f"downgraded {requested} -> {DOWNGRADE_NOTES}: linear extrapolation "
                        f"of the {prev['notes']}-note tier x{PREDICTION_SAFETY} predicted "
                        f"{estimate:.0f}s > its {timeout:.0f}s budget share "
                        f"(8k estimate {downgrade_estimate:.0f}s)"
                    )
                    log(tier_note)
                    if downgrade_estimate > timeout:
                        tier_note += "; 8k estimate also exceeded the share, attempted anyway"
                else:
                    log(
                        f"warning: estimate {estimate:.0f}s exceeds timeout {timeout:.0f}s "
                        f"for {requested} notes; attempting anyway"
                    )

        log(f"tier {notes_n} notes starting (timeout {timeout:.0f}s)")
        tier = _run_tier(notes_n, timeout, prev)
        if tier_note:
            tier["note"] = (tier_note + " | " + tier["note"]).strip(" |")

        # Hard-timeout fallback for the top tier: retry once at 8k if budget allows.
        if (
            tier["status"] == "timeout"
            and notes_n >= DOWNGRADE_NOTES
            and prev is not None
        ):
            remaining_after = TOTAL_BUDGET_S - elapsed() - CLEANUP_RESERVE_S
            retry_estimate = _predict_seconds(DOWNGRADE_NOTES, prev)
            if notes_n > DOWNGRADE_NOTES and remaining_after > retry_estimate * 1.2:
                downgrade_note = (
                    f"{notes_n}-note child timed out after {timeout:.0f}s; retried at "
                    f"{DOWNGRADE_NOTES} notes with {remaining_after:.0f}s remaining "
                    f"(estimate {retry_estimate:.0f}s)"
                )
                log(downgrade_note)
                retry = _run_tier(DOWNGRADE_NOTES, remaining_after, prev)
                retry["note"] = (downgrade_note + " | " + retry["note"]).strip(" |")
                tier["timeout_tier_notes"] = tier["notes"]
                results.append(tier)
                tier = retry
            else:
                tier["note"] += "; no budget left for an 8k retry"

        # Repeats: extra fresh children at the settled size, budget permitting.
        tier_runs = [tier]
        for attempt in range(2, repeats + 1):
            remaining_before = TOTAL_BUDGET_S - elapsed() - CLEANUP_RESERVE_S
            if remaining_before <= 10.0:
                run_notes.append(
                    f"{tier.get('notes')}-note tier: only {remaining_before:.1f}s of budget "
                    f"left, stopped after {len(tier_runs)} repeat(s)"
                )
                break
            repeat_timeout = (
                remaining_before if is_final else max(60.0, remaining_before * 0.55)
            )
            run = _run_tier(tier["notes"], repeat_timeout, prev)
            run["note"] = f"repeat {attempt}: {run['note']}"
            tier_runs.append(run)

        ok_runs = [r for r in tier_runs if r.get("status") == "ok"]
        if len(ok_runs) >= 2:
            tier = _median_shape(ok_runs, repeats)
            tier["note"] = (tier_runs[0].get("note", "") + " | " + tier["note"]).strip(" |")
        else:
            tier = tier_runs[0]
        failed_repeats = [r for r in tier_runs if r.get("status") != "ok"]
        if failed_repeats and ok_runs:
            run_notes.append(
                f"{tier['notes']}-note tier: {len(failed_repeats)} repeat(s) failed or "
                f"timed out; median over the {len(ok_runs)} ok run(s)"
            )
        results.append(tier)
        if tier.get("status") == "ok":
            log(
                f"tier {tier['notes']}: rebuild {tier['cold_rebuild_ms']:.0f}ms, "
                f"p50 {tier['lexical_search_p50_ms']:.1f}ms, "
                f"p95 {tier['lexical_search_p95_ms']:.1f}ms, "
                f"peakWS {_fmt_mb(tier.get('peak_working_set_bytes'))}MB"
            )
        else:
            log(f"tier {tier['notes']}: {tier['status']} — {tier.get('reason', '')}")
        position += 1

    ok_tiers = [t for t in results if t.get("status") == "ok"]
    scaling = [
        _pair_scaling(smaller, larger) for smaller, larger in pairwise(ok_tiers)
    ]
    if any(t["status"] == "timeout" for t in results):
        run_notes.append("at least one tier hit its hard timeout; see tier notes")
    if any(t.get("requested_notes") != t.get("notes") for t in results):
        run_notes.append("a tier was downgraded from its requested size; see tier notes")

    memory_methods = {
        t["memory"].get("method", "n/a")
        for t in results
        if isinstance(t.get("memory"), dict)
    }
    sorted_methods = sorted(memory_methods)
    meta = {
        "schema": "sb-scale-bench/1",
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": f"{Path(sys.executable).name} " + " ".join(sys.argv),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "sb_rag_semantic": "0",
        "generator": "sha256-counter",
        "quick": quick,
        "tier_sizes": tiers_requested,
        "tier_sizes_source": "--tiers" if tiers else ("--quick" if quick else "default"),
        "repeats": repeats,
        "model_cache": model_cache,
        "sample_interval_s": SAMPLE_INTERVAL_S,
        "total_budget_s": TOTAL_BUDGET_S,
        "memory_method": sorted_methods[0] if len(sorted_methods) == 1 else sorted_methods,
        "total_elapsed_s": round(elapsed(), 1),
    }
    # Caller-facing summary at the requested scale. The *_10k fields come from
    # the tier requested at 10000 notes and are null (with a run note) when
    # that tier is absent, failed, or was downgraded below 10000 — an 8k or
    # 5k number must never masquerade as a 10k one.
    ten_k = next((t for t in results if t.get("requested_notes") == 10000), None)
    p50_10k_ms = p95_10k_ms = peak_ws_mb_10k = None
    if ten_k is None:
        run_notes.append("no 10000-note tier was requested; the *_10k summary fields are null")
    elif ten_k.get("status") != "ok":
        run_notes.append(
            f"the 10000-note tier finished as {ten_k.get('status')}; "
            "the *_10k summary fields are null"
        )
    elif ten_k.get("notes") != 10000:
        run_notes.append(
            f"the 10000-note tier ran at {ten_k.get('notes')} notes after downgrade; "
            "the *_10k summary fields are null"
        )
    else:
        p50_10k_ms = ten_k["lexical_search_p50_ms"]
        p95_10k_ms = ten_k["lexical_search_p95_ms"]
        peak_bytes = ten_k.get("peak_working_set_bytes")
        peak_ws_mb_10k = round(peak_bytes / (1024 * 1024), 1) if peak_bytes else None
    rebuild_total_s = round(
        sum(t["cold_rebuild_ms"] for t in results if t.get("status") == "ok") / 1000.0, 3
    )
    output = {
        "meta": meta,
        "p50_10k_ms": p50_10k_ms,
        "p95_10k_ms": p95_10k_ms,
        "rebuild_total_s": rebuild_total_s,
        "peak_ws_mb_10k": peak_ws_mb_10k,
        "tiers": results,
        "scaling": scaling,
        "run_notes": run_notes,
    }

    report_path = Path(__file__).resolve().parent / "scale-report.md"
    try:
        _write_report(report_path, meta, results, scaling, run_notes)
        log(f"report written to {report_path}")
    except Exception as error:  # noqa: BLE001 - the JSON is still the contract
        output["report_error"] = f"{type(error).__name__}: {error}"
        log(f"report write failed: {error}")

    print(json.dumps(output, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] == "--tier-child":
        return tier_child_main()
    usage = (
        "usage: scale.py [--quick] [--tiers N[,N...]] [--model-cache PATH] [--repeats N]"
    )

    def fail(message: str) -> int:
        print(f"{message}; {usage}", file=sys.stderr)
        return 2

    quick = False
    repeats = 1
    tiers: list[int] | None = None
    model_cache: str | None = None
    rest: list[str] = []
    index = 0
    while index < len(args):
        token = args[index]
        if token == "--quick":
            quick = True
        elif token == "--repeats":
            index += 1
            if index >= len(args):
                return fail("--repeats needs a value")
            try:
                repeats = int(args[index])
            except ValueError:
                return fail(f"--repeats needs an integer, got {args[index]!r}")
            if repeats < 1:
                return fail("--repeats must be >= 1")
        elif token == "--tiers":
            index += 1
            if index >= len(args):
                return fail("--tiers needs a value")
            try:
                tiers = [int(part) for part in args[index].split(",")]
            except ValueError:
                return fail(f"--tiers needs comma-separated integers, got {args[index]!r}")
            if not tiers or any(n < 1 for n in tiers):
                return fail("--tiers values must be >= 1")
        elif token == "--model-cache":
            index += 1
            if index >= len(args):
                return fail("--model-cache needs a value")
            model_cache = args[index].strip()
            if not model_cache:
                return fail("--model-cache needs a non-empty path")
        else:
            rest.append(token)
        index += 1
    if rest:
        return fail(f"unknown arguments: {rest}")
    return scale_main(quick, repeats, tiers, model_cache)


if __name__ == "__main__":
    sys.exit(main())
