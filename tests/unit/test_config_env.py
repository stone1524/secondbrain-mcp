"""Configuration regression: the default vault and the embedder knobs."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from secondbrain_mcp.core import config
from secondbrain_mcp.core.config import Settings, load_settings

REPO_ROOT = Path(__file__).resolve().parents[2]


def _clear_vault_env(monkeypatch) -> None:
    monkeypatch.delenv("SB_VAULT_ROOT", raising=False)
    monkeypatch.delenv("OBSIDIAN_VAULT_ROOT", raising=False)
    monkeypatch.delenv("SB_STATE_ROOT", raising=False)
    monkeypatch.delenv("SB_RAG_DB", raising=False)


def test_default_vault_is_the_bundled_demo_vault(tmp_path: Path, monkeypatch) -> None:
    """MCP clients launch the server from arbitrary working directories; a
    cwd-relative default crashed at startup while the README promised the repo's
    demo vault."""
    _clear_vault_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    settings = load_settings()
    assert settings.vault_root == config._bundled_demo_vault().resolve()
    assert settings.is_demo_vault is True, "the silent fallback must be visible"


def test_explicit_vault_root_is_not_marked_demo(tmp_path: Path, monkeypatch) -> None:
    _clear_vault_env(monkeypatch)
    monkeypatch.setenv("SB_VAULT_ROOT", str(tmp_path))
    settings = load_settings()
    assert settings.vault_root == tmp_path.resolve()
    assert settings.is_demo_vault is False


def test_default_vault_falls_back_to_cwd_when_bundled_missing(
    tmp_path: Path, monkeypatch
) -> None:
    """Installed as a wheel only the package ships, so without the bundled
    directory the historical cwd-relative default remains the fallback."""
    _clear_vault_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "demo-vault").mkdir()
    monkeypatch.setattr(
        config, "_bundled_demo_vault", lambda: tmp_path / "nowhere" / "demo-vault"
    )
    settings = load_settings()
    assert settings.vault_root == (tmp_path / "demo-vault").resolve()


def test_model_cache_knob_is_read(tmp_path: Path, monkeypatch) -> None:
    """SB_RAG_MODEL_CACHE was documented as required for offline deployments but
    no code read it; it now lands in Settings and reaches the embedder."""
    _clear_vault_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    cache = tmp_path / "models"

    monkeypatch.setenv("SB_RAG_MODEL_CACHE", str(cache))
    assert load_settings().model_cache == str(cache)

    monkeypatch.delenv("SB_RAG_MODEL_CACHE", raising=False)
    assert load_settings().model_cache is None


def test_build_embedder_forwards_cache_dir_and_batch_size(monkeypatch) -> None:
    """The documented knobs (SB_RAG_MODEL_CACHE / SB_RAG_EMBED_BATCH) must reach
    the embedding backend instead of dying in Settings."""
    import secondbrain_mcp.index.embed as embed_module
    from secondbrain_mcp.index.embed import ModelInfo

    captured: dict = {}

    class Recorder:
        def __init__(self, model_name: str, *, cache_dir=None, batch_size=0):
            captured["model"] = model_name
            captured["cache_dir"] = cache_dir
            captured["batch_size"] = batch_size
            self._info = ModelInfo(name=model_name, dim=2, revision="t", prefix_scheme="plain")

        @property
        def info(self) -> ModelInfo:
            return self._info

    monkeypatch.setattr(embed_module, "FastEmbedEmbedder", Recorder)
    embedder = embed_module.build_embedder(
        "BAAI/bge-small-zh-v1.5", enabled=True, cache_dir="/models", batch_size=4
    )
    assert isinstance(embedder, Recorder)
    assert captured == {
        "model": "BAAI/bge-small-zh-v1.5",
        "cache_dir": "/models",
        "batch_size": 4,
    }
    # Disabled keeps returning the null object.
    assert isinstance(
        embed_module.build_embedder("m", enabled=False, cache_dir="/models"),
        embed_module.LexicalOnlyEmbedder,
    )


def test_semantic_floor_cross_knob_is_read(tmp_path: Path, monkeypatch) -> None:
    """The cross-language floor ships a default (0.42, calibrated on the demo
    vault) and is overridable like every other retrieval knob."""
    _clear_vault_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    assert load_settings().semantic_floor_cross == 0.42
    monkeypatch.setenv("SB_SEMANTIC_FLOOR_CROSS", "0.3")
    assert load_settings().semantic_floor_cross == 0.3


def test_archive_dirname_must_fold_to_the_policy_literal(tmp_path: Path, monkeypatch) -> None:
    """SB_ARCHIVE_DIRNAME was a documented knob that silently broke the
    'history never enters default answers' invariant: the zone rules kept
    classifying 98_archive while ArchiveService wrote to the configured
    directory, so a renamed archive got indexed, embedded, and served. The
    archive location is policy now; a divergent value must stop the server at
    startup instead of quietly misclassifying the archive."""
    _clear_vault_env(monkeypatch)
    monkeypatch.setenv("SB_VAULT_ROOT", str(tmp_path))
    monkeypatch.setenv("SB_ARCHIVE_DIRNAME", "97_History")
    with pytest.raises(config.ConfigError) as caught:
        load_settings()
    message = str(caught.value)
    assert "SB_ARCHIVE_DIRNAME" in message
    assert "98_Archive" in message
    # Case variants name the same classified zone on every platform (the rules
    # run against lower-cased paths) and stay accepted.
    for accepted in ("98_Archive", "98_archive", "98_ARCHIVE"):
        monkeypatch.setenv("SB_ARCHIVE_DIRNAME", accepted)
        assert load_settings().archive_dirname == accepted, accepted
    monkeypatch.delenv("SB_ARCHIVE_DIRNAME", raising=False)
    assert load_settings().archive_dirname == "98_Archive"


def test_stdio_main_reports_a_config_error_without_a_traceback(tmp_path: Path) -> None:
    """SB_VAULT_ROOT pointing nowhere used to die with a raw traceback before
    the protocol started — the MCP client saw only a closed stream, and the
    only recovery hint was buried in stderr. main() now prints one actionable
    line naming the variable and exits 2."""
    environment = {**os.environ, "SB_VAULT_ROOT": str(tmp_path / "nonexistent-vault-xyz")}
    environment["PYTHONPATH"] = str(REPO_ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-m", "secondbrain_mcp.adapters.mcp_stdio"],
        input="",
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=environment,
        cwd=REPO_ROOT,
        timeout=120,
        check=False,
    )
    assert result.returncode == 2, result.stderr[-2000:]
    assert "Configuration error" in result.stderr
    assert "SB_VAULT_ROOT" in result.stderr
    assert "Traceback" not in result.stderr


def test_index_rebuild_lock_stale_seconds_default_is_3600(tmp_path: Path, monkeypatch) -> None:
    """The index-rebuild lock window ships its own default (3600s), separate
    from the per-note SB_STALE_LOCK_SECONDS (300s): an embedded rebuild runs
    minutes at 10k notes, so the per-note window would expire under it."""
    _clear_vault_env(monkeypatch)
    monkeypatch.setenv("SB_VAULT_ROOT", str(tmp_path))
    monkeypatch.delenv("SB_INDEX_REBUILD_LOCK_STALE_SECONDS", raising=False)
    monkeypatch.delenv("SB_STALE_LOCK_SECONDS", raising=False)
    settings = load_settings()
    assert settings.index_rebuild_lock_stale_seconds == 3600.0
    assert settings.stale_lock_seconds == 300.0


def test_index_rebuild_lock_stale_seconds_override_is_parsed(
    tmp_path: Path, monkeypatch
) -> None:
    _clear_vault_env(monkeypatch)
    monkeypatch.setenv("SB_VAULT_ROOT", str(tmp_path))
    monkeypatch.setenv("SB_INDEX_REBUILD_LOCK_STALE_SECONDS", "1800")
    monkeypatch.setenv("SB_STALE_LOCK_SECONDS", "111")
    settings = load_settings()
    assert settings.index_rebuild_lock_stale_seconds == 1800.0
    assert settings.stale_lock_seconds == 111.0, (
        "the per-note knob keeps its own parsed value"
    )


def test_index_rebuild_lock_stale_seconds_rejects_non_numeric(
    tmp_path: Path, monkeypatch
) -> None:
    _clear_vault_env(monkeypatch)
    monkeypatch.setenv("SB_VAULT_ROOT", str(tmp_path))
    monkeypatch.setenv("SB_INDEX_REBUILD_LOCK_STALE_SECONDS", "abc")
    with pytest.raises(config.ConfigError) as caught:
        load_settings()
    assert "SB_INDEX_REBUILD_LOCK_STALE_SECONDS" in str(caught.value)


def test_fastembed_embedder_does_not_load_the_model_at_init(monkeypatch) -> None:
    """Constructing the backend for a known model must not import fastembed,
    load the ONNX session, or run the dimension probe: booting the gateway
    pays none of that until the first vector call. The dim comes from the
    known-dims table (verified against fastembed's shipped catalog and the
    production model cache: bge-small-zh-v1.5 probed dim = 512), and the
    stored ModelInfo fingerprint must stay byte-identical to the eager path.
    """
    pytest.importorskip("fastembed")
    import fastembed

    import secondbrain_mcp.index.embed as embed_module

    class _MustNotLoad:
        def __init__(self, *args, **kwargs):
            raise AssertionError(
                "TextEmbedding must not be constructed at __init__ time"
            )

    monkeypatch.setattr(fastembed, "TextEmbedding", _MustNotLoad)

    embedder = embed_module.FastEmbedEmbedder(
        "BAAI/bge-small-zh-v1.5", cache_dir="/models", batch_size=8, threads=2
    )
    assert embedder._model is None, "the ONNX session must not load at __init__"
    assert embedder.info.dim == 512
    assert embedder.info.prefix_scheme == "plain"
    assert embedder._model is None, "known-model .info must not load the backend"


def test_lazy_embedder_failure_surfaces_degraded_reason_on_search_and_status(
    tmp_path: Path, monkeypatch
) -> None:
    """A model that cannot load must fail LAZILY: constructing the backend
    succeeds (the eager constructor raised here), the first vector use fails
    and sticks, and both search and index_status degrade to lexical with the
    failure reason surfaced."""
    pytest.importorskip("fastembed")
    import fastembed

    import secondbrain_mcp.adapters.mcp_stdio as stdio
    import secondbrain_mcp.index.embed as embed_module

    vault = tmp_path / "vault"
    (vault / "00_Inbox/Web").mkdir(parents=True)
    (vault / "00_Inbox/Web/note.md").write_text("# 笔记\n\n内容正文\n", encoding="utf-8")

    class _BrokenBackend:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("offline cache miss")

    monkeypatch.setattr(fastembed, "TextEmbedding", _BrokenBackend)

    direct = embed_module.FastEmbedEmbedder("BAAI/bge-small-zh-v1.5")
    assert direct._model is None
    assert direct.degraded_reason is None, "construction must not touch the model"

    settings = Settings(
        vault_root=vault.resolve(),
        state_root=tmp_path / "state",
        agent_label="t",
        rag_db=tmp_path / "state" / "index.db",
        audit_log=tmp_path / "state" / "logs" / "gateway-audit.jsonl",
        lock_dir=tmp_path / "state" / "locks",
        semantic_enabled=True,
    )
    tools, _ = stdio.build_registry(settings)

    result = stdio.dispatch("search", {"query": "笔记", "verbosity": "full"}, tools)
    assert result["hits"], "must degrade to lexical hits"
    assert result["diagnostics"]["semantic_enabled"] is False
    assert "offline cache miss" in result["degraded_reason"]

    compact = stdio.dispatch("search", {"query": "笔记"}, tools)
    assert "offline cache miss" in compact["degraded_reason"]

    status = stdio.dispatch("index_status", {}, tools)
    assert "offline cache miss" in status["degraded_reason"]


def test_degraded_embedder_is_visible_in_search_and_status(
    tmp_path: Path, monkeypatch
) -> None:
    """A missing semantic extra used to degrade silently: the payload kept
    promising mode=hybrid while diagnostics said semantic_enabled=false, and
    nothing explained the gap. The failure reason now rides on index_status
    and every degraded search."""
    import secondbrain_mcp.adapters.mcp_stdio as stdio
    import secondbrain_mcp.index.embed as embed_module

    vault = tmp_path / "vault"
    (vault / "00_Inbox").mkdir(parents=True)
    (vault / "00_Inbox" / "Web").mkdir()
    (vault / "00_Inbox/Web/note.md").write_text("# 笔记\n\n内容正文\n", encoding="utf-8")

    def broken(*args, **kwargs):
        raise embed_module.EmbedderUnavailable(
            "fastembed is not installed; install the 'semantic' extra"
        )

    monkeypatch.setattr(stdio, "build_embedder", broken)
    settings = Settings(
        vault_root=vault.resolve(),
        state_root=tmp_path / "state",
        agent_label="t",
        rag_db=tmp_path / "state" / "index.db",
        audit_log=tmp_path / "state" / "logs" / "gateway-audit.jsonl",
        lock_dir=tmp_path / "state" / "locks",
    )
    tools, _ = stdio.build_registry(settings)
    result = stdio.dispatch("search", {"query": "笔记", "verbosity": "full"}, tools)
    assert result["diagnostics"]["semantic_enabled"] is False
    assert "semantic' extra" in result["degraded_reason"]
    compact = stdio.dispatch("search", {"query": "笔记"}, tools)
    assert "semantic' extra" in compact["degraded_reason"]
    status = stdio.dispatch("index_status", {}, tools)
    assert "semantic' extra" in status["degraded_reason"]
