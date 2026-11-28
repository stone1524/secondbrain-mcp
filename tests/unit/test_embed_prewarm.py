"""Thread-safe lazy model load and startup prewarm.

The lazy FastEmbedEmbedder moved the ONNX session load to the first vector
call. Two things followed from that:

1. Two callers can reach ``_ensure_model`` at the same time — the prewarm
   thread and the first query, or two queries on a threaded server. Without a
   lock both construct a session (double peak RSS, double load time, and the
   loser's session is dropped on the floor), so the load is exactly-once.
2. The load then lands *inside* the first hybrid query, after the client has
   already started waiting. A daemon thread warms it during protocol startup,
   and it must be strictly best-effort: never blocking startup, never crashing
   it, never started when there is no model to load.
"""

from __future__ import annotations

import threading
import time

import pytest

import secondbrain_mcp.adapters.mcp_stdio as stdio
import secondbrain_mcp.index.embed as embed_module
from secondbrain_mcp.core.config import Settings
from secondbrain_mcp.index.embed import FastEmbedEmbedder, LexicalOnlyEmbedder


class _SlowBackend:
    """fastembed.TextEmbedding stand-in: counts constructions, loads slowly."""

    constructed = 0
    delay = 0.05
    lock = threading.Lock()

    def __init__(self, *args, **kwargs):
        with type(self).lock:
            type(self).constructed += 1
        time.sleep(type(self).delay)

    def embed(self, texts):
        import numpy as np

        for _ in texts:
            yield np.ones(4, dtype=np.float32)


class _BrokenBackend:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("offline cache miss")


def _install(monkeypatch, backend) -> None:
    pytest.importorskip("fastembed")
    import fastembed

    monkeypatch.setattr(fastembed, "TextEmbedding", backend)


def test_concurrent_first_use_constructs_the_model_once(monkeypatch) -> None:
    """8 threads racing encode_query: one ONNX session, not eight.

    Without the lock every caller saw ``_model is None`` and built its own
    session; the delay widens that window so the race is deterministic rather
    than lucky.
    """
    _install(monkeypatch, _SlowBackend)
    _SlowBackend.constructed = 0
    embedder = FastEmbedEmbedder("custom/unknown-model")

    barrier = threading.Barrier(8)
    errors: list[BaseException] = []

    def _call() -> None:
        try:
            barrier.wait(timeout=10)
            embedder.encode_query("hello")
        except BaseException as error:  # noqa: BLE001 - surfaced by the assert below
            errors.append(error)

    threads = [threading.Thread(target=_call) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not errors, errors
    assert _SlowBackend.constructed == 1, (
        f"the model must load exactly once, got {_SlowBackend.constructed} constructions"
    )


def test_prewarm_returns_false_and_sets_degraded_reason_on_failure(monkeypatch) -> None:
    """A prewarm that fails must not raise, and must leave the sticky reason
    behind so the failure surfaces on search/index_status instead of vanishing
    inside a daemon thread."""
    _install(monkeypatch, _BrokenBackend)
    embedder = FastEmbedEmbedder("BAAI/bge-small-zh-v1.5")

    assert embedder.prewarm() is False
    assert embedder.degraded_reason is not None
    assert "offline cache miss" in embedder.degraded_reason
    # Sticky: a second prewarm re-raises the same reason internally and still
    # answers False rather than retrying the doomed load.
    assert embedder.prewarm() is False
    with pytest.raises(embed_module.EmbedderUnavailable) as caught:
        embedder.encode_query("x")
    assert "offline cache miss" in str(caught.value)


def test_prewarm_returns_true_when_the_model_loads(monkeypatch) -> None:
    _install(monkeypatch, _SlowBackend)
    _SlowBackend.delay = 0.0
    _SlowBackend.constructed = 0
    embedder = FastEmbedEmbedder("custom/unknown-model")

    assert embedder.prewarm() is True
    assert embedder._model is not None
    assert embedder.degraded_reason is None


def _settings(tmp_path, **overrides) -> Settings:
    vault = tmp_path / "vault"
    vault.mkdir(parents=True, exist_ok=True)
    state = tmp_path / "state"
    return Settings(
        vault_root=vault.resolve(),
        state_root=state,
        agent_label="test",
        rag_db=state / "index.db",
        audit_log=state / "logs" / "audit.jsonl",
        lock_dir=state / "locks",
        **overrides,
    )


def test_prewarm_thread_is_not_started_when_disabled(tmp_path) -> None:
    """SB_RAG_PREWARM=0: the operator pays no background thread or peak RSS."""
    embedder = FastEmbedEmbedder.__new__(FastEmbedEmbedder)
    embedder.prewarm = lambda: pytest.fail("prewarm must not run when disabled")  # type: ignore[method-assign]

    assert stdio.start_prewarm(embedder, _settings(tmp_path, prewarm=False)) is None


def test_prewarm_thread_is_not_started_for_a_lexical_only_embedder(tmp_path) -> None:
    """Pure-lexical mode has no ONNX session to load: a thread for it would be
    a no-op pretending to be work."""
    assert stdio.start_prewarm(LexicalOnlyEmbedder(), _settings(tmp_path)) is None


def test_prewarm_thread_starts_and_survives_a_raising_prewarm(tmp_path) -> None:
    """Startup must never be taken down by the optional optimization: the
    thread is started (so the work happens) and an exception inside it is
    swallowed rather than escaping as an unhandled thread exception."""

    class _Raising:
        called = False

        def prewarm(self) -> bool:
            type(self).called = True
            raise RuntimeError("boom")

    embedder = _Raising()
    thread = stdio.start_prewarm(embedder, _settings(tmp_path))

    assert thread is not None
    assert thread.daemon is True, "a daemon thread must not keep the process alive"
    assert thread.name == "sb-embed-prewarm"
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert embedder.called is True
