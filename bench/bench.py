"""Performance benchmark for secondbrain-mcp (standard library only).

Turns "it should be fast enough" into four numbers per run, so an optimization
either moves them or it does not.

One run measures four things against a synthetic vault of 1500 deterministic
notes (built under the system temp directory, removed afterwards):

  1. ``cold_rebuild_ms``         — lexical-mode full index rebuild
                                   (``index_vault(..., embedder=None, force=True)``
                                   on a fresh sqlite db).
  2. ``lexical_search_p50_ms`` / ``lexical_search_p95_ms``
                                — 30 lexical queries against the rebuilt
                                   index, timed in the same process, one
                                   ``Searcher`` instance reused (the serving
                                   pattern in ``adapters/mcp_stdio.py``), one
                                   untimed warm-up query excluded.
  3. ``hybrid_search_p50_ms`` / ``hybrid_search_p95_ms``
                                — 30 hybrid queries against an index built
                                   with the fastembed embedder. The whole
                                   hybrid phase runs in a child process; it is
                                   measured only when the embedder initializes
                                   in under 60 s, otherwise the metrics are
                                   ``ms=0`` with a ``skipped: ...`` note.
  4. ``entry_import_ms``         — wall clock of a cold subprocess running
                                   ``import secondbrain_mcp.adapters.mcp_stdio``
                                   (median of 3 runs).

Usage:
    python secondbrain-mcp/bench/bench.py

Total run time targets <= 4 minutes: the hybrid phase is only started when
enough of that budget remains, and the child is killed (-> ``skipped``) if it
overruns its share.

Determinism: note content is generated from a fixed seed and index-derived
templates, so the corpus bytes are identical across runs. Only the temp
directory location differs. The last line on stdout is exactly one JSON
object; all progress logging goes to stderr:

    {"metrics": [{"name": "cold_rebuild_ms", "ms": 123.4, "note": ""}, ...]}
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

# ---------------------------------------------------------------- constants

NOTE_COUNT = 1500
QUERY_COUNT = 30
TOTAL_BUDGET_S = 240.0  # the ask's "total <= 4 minutes" target
EMBEDDER_INIT_GATE_S = 60.0  # hybrid is only measured when init beats this
MODEL_NAME = "BAAI/bge-small-zh-v1.5"  # mirrors core/config.py Settings.embed_model
IMPORT_RUNS = 3
CLEANUP_RESERVE_S = 5.0  # kept aside for result printing and temp cleanup
HYBRID_MIN_BUDGET_S = 40.0  # do not even start the child with less left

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
# guaranteed to match the generated corpus.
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
    print(f"[bench] {message}", file=sys.stderr, flush=True)


def percentile(samples: list[float], p: float) -> float:
    """Nearest-rank percentile: the ceil(p/100 * n)-th smallest value."""
    if not samples:
        return 0.0
    ordered = sorted(samples)
    rank = max(1, math.ceil(p / 100.0 * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


# ------------------------------------------------------------ synthetic vault

def _note_rel(index: int) -> str:
    """Bucket notes across indexed zones (none under 95_Private/98_Archive)."""
    if index < 150:
        return f"00_Inbox/Web/note-{index:04d}.md"
    if index < 750:
        return f"10_Projects/p{(index // 5) % 20:02d}/note-{index:04d}.md"
    if index < 1200:
        return f"20_Areas/a{(index // 5) % 15:02d}/note-{index:04d}.md"
    return f"30_Resources/Notes/note-{index:04d}.md"


class _Deterministic:
    """Reproducible value stream derived from SHA-256, not from an RNG.

    Benchmark corpora must be byte-identical between runs, and nothing here is
    a security decision, so a counter fed through SHA-256 gives the spread a
    random source would without borrowing one: no seed state to reason about,
    no crypto-shaped API to misread, and note i is the same note in every tier.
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


def build_vault(root: Path) -> None:
    rng = _Deterministic("bench-vault")
    for index in range(NOTE_COUNT):
        rel = _note_rel(index)
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_note_content(rng, index), encoding="utf-8")


# ------------------------------------------------------------ parent phases

def phase_cold_rebuild(vault: Path, db: Path) -> tuple[float, str]:
    from secondbrain_mcp.index.indexer import index_vault

    started = time.perf_counter()
    report = index_vault(vault, db, embedder=None, force=True)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    note = (
        f"index_vault(force=True) on a fresh sqlite db, lexical-only embedder; "
        f"indexed={report.indexed}, skipped={report.skipped}, "
        f"chunks={report.chunks}; synthetic vault of {NOTE_COUNT} notes; "
        f"python {sys.version_info.major}.{sys.version_info.minor}, "
        f"{os.cpu_count()} cpus"
    )
    if report.indexed != NOTE_COUNT:
        note += f"; WARNING indexed != {NOTE_COUNT}"
    return elapsed_ms, note


def phase_lexical_queries(db: Path) -> tuple[list[float], int]:
    from secondbrain_mcp.index.searcher import Query, Searcher

    searcher = Searcher(db, embedder=None)
    searcher.search(Query(text=_QUERIES[0], mode="lexical"))  # warm-up (numpy import etc.)
    latencies: list[float] = []
    zero_hits = 0
    for text in _QUERIES:
        started = time.perf_counter()
        hits, _diagnostics = searcher.search(Query(text=text, mode="lexical"))
        latencies.append((time.perf_counter() - started) * 1000.0)
        if not hits:
            zero_hits += 1
    return latencies, zero_hits


def phase_import() -> tuple[float, str]:
    code = "import secondbrain_mcp.adapters.mcp_stdio"
    samples: list[float] = []
    errors: list[str] = []
    for _ in range(IMPORT_RUNS):
        started = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if proc.returncode != 0:
            errors.append((proc.stderr or "").strip()[-200:])
            continue
        samples.append(elapsed_ms)
    if not samples:
        return 0.0, "failed: import subprocess rc!=0: " + " | ".join(errors)[:300]
    return statistics.median(samples), (
        f"median of {len(samples)} cold subprocess runs "
        f"(wall clock incl. interpreter startup)"
    )


# ------------------------------------------------------------ hybrid child

def _init_embedder_bounded() -> tuple[object, float, str]:
    """Construct the fastembed embedder with a hard 60 s gate.

    The constructor loads (and, on a machine without a warm cache, downloads)
    the ONNX model, so it must never be allowed to hang the run. It runs in a
    daemon thread and the gate is enforced by joining with a timeout.
    """
    from secondbrain_mcp.index.embed import FastEmbedEmbedder

    box: dict = {}

    def worker() -> None:
        try:
            box["embedder"] = FastEmbedEmbedder(MODEL_NAME)
        except BaseException as error:  # noqa: BLE001 - reported, never raised
            box["error"] = f"{type(error).__name__}: {error}"

    thread = threading.Thread(target=worker, daemon=True)
    started = time.perf_counter()
    thread.start()
    thread.join(EMBEDDER_INIT_GATE_S)
    init_ms = (time.perf_counter() - started) * 1000.0
    if thread.is_alive():
        return None, init_ms, (
            f"skipped: embedder init did not finish within the "
            f"{EMBEDDER_INIT_GATE_S:.0f}s gate (init_ms>={init_ms:.0f}; "
            f"model {MODEL_NAME} not cached and download too slow or blocked)"
        )
    if "error" in box:
        return None, init_ms, (
            f"skipped: embedder init failed after {init_ms:.0f}ms: {box['error']}"
        )
    if init_ms >= EMBEDDER_INIT_GATE_S * 1000:
        return None, init_ms, (
            f"skipped: embedder init took {init_ms:.0f}ms "
            f"(>= {EMBEDDER_INIT_GATE_S:.0f}s gate)"
        )
    return box["embedder"], init_ms, ""


def hybrid_child_main() -> int:
    """Child-process entry.

    Paths arrive through environment variables set by the parent that just
    created them, so no user-controlled string ever reaches a filesystem call
    here: this process only ever reads the temp vault its parent built.
    """
    vault = Path(os.environ["SB_BENCH_VAULT"])
    db = Path(os.environ["SB_BENCH_DB"])
    result_file = Path(os.environ["SB_BENCH_RESULT"])
    payload: dict
    try:
        embedder, init_ms, skip_reason = _init_embedder_bounded()
        if embedder is None:
            payload = {"status": "skipped", "reason": skip_reason}
        else:
            from secondbrain_mcp.index.indexer import index_vault
            from secondbrain_mcp.index.searcher import Query, Searcher

            started = time.perf_counter()
            report = index_vault(vault, db, embedder=embedder, force=True)
            rebuild_ms = (time.perf_counter() - started) * 1000.0

            searcher = Searcher(db, embedder=embedder)
            searcher.search(Query(text=_QUERIES[0]))  # warm-up: vector matrix load
            latencies: list[float] = []
            zero_hits = 0
            for text in _QUERIES:
                started = time.perf_counter()
                hits, _diagnostics = searcher.search(Query(text=text))
                latencies.append((time.perf_counter() - started) * 1000.0)
                if not hits:
                    zero_hits += 1
            payload = {
                "status": "ok",
                "init_ms": round(init_ms, 1),
                "rebuild_ms": round(rebuild_ms, 1),
                "indexed": report.indexed,
                "chunks": report.chunks,
                "embedded_chunks": report.embedded_chunks,
                "embedding_failures": report.embedding_failures,
                "latencies_ms": [round(value, 3) for value in latencies],
                "zero_hit_queries": zero_hits,
            }
    except BaseException as error:  # noqa: BLE001 - the parent reads the reason
        payload = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}

    with result_file.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    # Hard exit: a daemon thread stuck inside a hung model download must not
    # keep this process (and the parent's subprocess.run) alive.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def run_hybrid_child(timeout_s: float) -> dict:
    """Run the hybrid phase in a child process.

    The child learns its paths from the SB_BENCH_* environment variables this
    process set from its own temp-dir handles. No path arrives as a parameter,
    so there is no caller-supplied string that could point anywhere else.
    """
    command = [sys.executable, str(Path(__file__).resolve()), "--hybrid-child"]
    environment = dict(os.environ)
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env=environment,
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "skipped",
            "reason": (
                f"skipped: hybrid phase exceeded its {timeout_s:.0f}s share of "
                f"the {TOTAL_BUDGET_S:.0f}s total budget (embedder init passed "
                f"the {EMBEDDER_INIT_GATE_S:.0f}s gate, but the embedded "
                f"rebuild or the queries did not finish)"
            ),
        }
    result_path = Path(environment["SB_BENCH_RESULT"])
    if not result_path.exists():
        stderr_tail = (proc.stderr or "").strip()[-300:]
        return {
            "status": "failed",
            "reason": (
                f"failed: hybrid child exited rc={proc.returncode} without a "
                f"result file; stderr: {stderr_tail}"
            ),
        }
    with result_path.open(encoding="utf-8") as handle:
        return json.load(handle)


# ---------------------------------------------------------------- main

def bench_main() -> int:
    assert len(_QUERIES) == QUERY_COUNT, f"need exactly {QUERY_COUNT} queries"
    run_started = time.perf_counter()

    def elapsed() -> float:
        return time.perf_counter() - run_started

    metrics: list[dict] = []

    temp_root = Path(tempfile.mkdtemp(prefix="sb-bench-"))
    try:
        vault = temp_root / "vault"
        lexical_db = temp_root / "index.db"
        hybrid_db = temp_root / "hybrid.db"
        result_file = temp_root / "hybrid-result.json"
        # The hybrid child reads these from the environment; they are handles
        # this process just created under temp_root, never caller input.
        for name, handle in (
            ("SB_BENCH_VAULT", vault),
            ("SB_BENCH_DB", hybrid_db),
            ("SB_BENCH_RESULT", result_file),
        ):
            os.environ[name] = str(handle)

        # ---- synthetic vault ------------------------------------------------
        try:
            started = time.perf_counter()
            build_vault(vault)
            log(f"vault: {NOTE_COUNT} notes in {(time.perf_counter() - started):.1f}s at {vault}")
        except Exception as error:  # noqa: BLE001 - report, do not crash the JSON
            reason = f"failed: vault build {type(error).__name__}: {error}"
            for name in (
                "cold_rebuild_ms",
                "lexical_search_p50_ms",
                "lexical_search_p95_ms",
                "hybrid_search_p50_ms",
                "hybrid_search_p95_ms",
                "entry_import_ms",
            ):
                metrics.append({"name": name, "ms": 0.0, "note": reason})
            print(json.dumps({"metrics": metrics}))
            return 0

        # ---- 1) cold lexical rebuild ---------------------------------------
        try:
            rebuild_ms, rebuild_note = phase_cold_rebuild(vault, lexical_db)
        except Exception as error:  # noqa: BLE001
            rebuild_ms, rebuild_note = 0.0, f"failed: {type(error).__name__}: {error}"
        metrics.append({"name": "cold_rebuild_ms", "ms": round(rebuild_ms, 1), "note": rebuild_note})
        log(f"cold_rebuild_ms={rebuild_ms:.1f}")

        # ---- 2) lexical query latency --------------------------------------
        try:
            lexical_latencies, lexical_zero = phase_lexical_queries(lexical_db)
            lex_note = (
                f"{len(lexical_latencies)} lexical queries, one Searcher "
                f"reused (server pattern), 1 warm-up excluded, "
                f"nearest-rank percentiles; zero-hit queries: {lexical_zero}"
            )
            metrics.append({"name": "lexical_search_p50_ms", "ms": round(percentile(lexical_latencies, 50), 1), "note": lex_note})
            metrics.append({"name": "lexical_search_p95_ms", "ms": round(percentile(lexical_latencies, 95), 1), "note": lex_note})
            log(f"lexical p50={percentile(lexical_latencies, 50):.1f}ms p95={percentile(lexical_latencies, 95):.1f}ms zero_hit={lexical_zero}")
        except Exception as error:  # noqa: BLE001
            reason = f"failed: {type(error).__name__}: {error}"
            metrics.append({"name": "lexical_search_p50_ms", "ms": 0.0, "note": reason})
            metrics.append({"name": "lexical_search_p95_ms", "ms": 0.0, "note": reason})
            log(reason)

        # ---- 4) entry import (cheap; measured before the expensive child) --
        try:
            import_ms, import_note = phase_import()
        except Exception as error:  # noqa: BLE001
            import_ms, import_note = 0.0, f"failed: {type(error).__name__}: {error}"
        log(f"entry_import_ms={import_ms:.1f}")

        # ---- 3) hybrid query latency (child process, 60s init gate) --------
        remaining = TOTAL_BUDGET_S - elapsed() - CLEANUP_RESERVE_S
        if remaining < HYBRID_MIN_BUDGET_S:
            reason = (
                f"skipped: only {remaining:.1f}s of the {TOTAL_BUDGET_S:.0f}s "
                f"budget remained after earlier phases, below the "
                f"{HYBRID_MIN_BUDGET_S:.0f}s minimum for the hybrid phase"
            )
            payload = {"status": "skipped", "reason": reason}
        else:
            log(f"hybrid child starting with {remaining:.1f}s budget")
            payload = run_hybrid_child(remaining)

        if payload.get("status") == "ok":
            latencies = payload["latencies_ms"]
            hybrid_note = (
                f"model={MODEL_NAME}; embedder init {payload['init_ms']}ms "
                f"(<{EMBEDDER_INIT_GATE_S:.0f}s gate); embedded rebuild "
                f"{payload['rebuild_ms']}ms over {payload['indexed']} notes / "
                f"{payload['embedded_chunks']} embedded chunks "
                f"(failures={payload['embedding_failures']}); "
                f"{len(latencies)} hybrid queries in the child process, "
                f"1 warm-up excluded, nearest-rank percentiles; "
                f"zero-hit queries: {payload['zero_hit_queries']}"
            )
            metrics.append({"name": "hybrid_search_p50_ms", "ms": round(percentile(latencies, 50), 1), "note": hybrid_note})
            metrics.append({"name": "hybrid_search_p95_ms", "ms": round(percentile(latencies, 95), 1), "note": hybrid_note})
            log(f"hybrid p50={percentile(latencies, 50):.1f}ms p95={percentile(latencies, 95):.1f}ms")
        else:
            reason = payload.get("reason", "no result from hybrid child")
            prefix = "skipped" if payload.get("status") == "skipped" else "failed"
            note = reason if reason.startswith(prefix) else f"{prefix}: {reason}"
            metrics.append({"name": "hybrid_search_p50_ms", "ms": 0.0, "note": note})
            metrics.append({"name": "hybrid_search_p95_ms", "ms": 0.0, "note": note})
            log(note)

        # Metrics are appended in the order the ask numbers them (rebuild,
        # lexical, hybrid, import); the import phase merely *ran* earlier
        # because it is cheap and must not lose the hybrid child's budget.
        metrics.append({"name": "entry_import_ms", "ms": round(import_ms, 1), "note": import_note})

        log(f"total elapsed {elapsed():.1f}s")
        print(json.dumps({"metrics": metrics}))
        return 0
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] == "--hybrid-child":
        return hybrid_child_main()
    return bench_main()


if __name__ == "__main__":
    sys.exit(main())
