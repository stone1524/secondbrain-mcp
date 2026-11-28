"""Validated configuration.

Previously every knob was read ad hoc from ``os.environ`` at module import, with
no schema and no validation: a non-numeric ``max_per_run`` made ``slice(0, NaN)``
archive nothing while exiting 0, and five different environment variables named
the vault root with two scripts ignoring all of them.

All settings are resolved once, validated, and passed explicitly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .policy import ARCHIVE_DIRNAME, ARCHIVE_DIRNAME_KEY


class ConfigError(ValueError):
    """A configuration value is missing or malformed."""


# The index-rebuild lock must outlive a full embedded rebuild: measured 16.7s
# at 1.5k notes, ~111s linearly extrapolated at 10k, slower machines included.
# The per-note 300s window (SB_STALE_LOCK_SECONDS) expiring under a LIVE
# rebuild lets the next contender rotate the lock away and rebuild
# concurrently, so the rebuild window is its own knob, an order of magnitude
# above the per-note default.
INDEX_REBUILD_LOCK_STALE_SECONDS_DEFAULT = 3600.0


def _env_path(name: str, default: Path | None) -> Path | None:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return Path(raw).expanduser()


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from error
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {value}")
    return value


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as error:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from error


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


@dataclass(frozen=True, slots=True)
class Settings:
    vault_root: Path
    state_root: Path
    agent_label: str | None
    rag_db: Path
    audit_log: Path
    lock_dir: Path
    archive_dirname: str = ARCHIVE_DIRNAME
    inbox_folders: tuple[str, ...] = ("Web", "Conversations", "Files")
    stale_lock_seconds: float = 300.0
    # Separate knob from stale_lock_seconds: see
    # INDEX_REBUILD_LOCK_STALE_SECONDS_DEFAULT for why the rebuild window
    # cannot share the per-note one.
    index_rebuild_lock_stale_seconds: float = INDEX_REBUILD_LOCK_STALE_SECONDS_DEFAULT
    semantic_enabled: bool = True
    embed_model: str = "BAAI/bge-small-zh-v1.5"
    embed_batch: int = 0
    model_cache: str | None = None
    # Load the embedding backend on a daemon thread at gateway startup instead
    # of paying the ONNX session load inside the first hybrid query. Costs a
    # background thread and peak RSS for a session that may never search
    # semantically, so it stays switchable off (SB_RAG_PREWARM=0).
    prewarm: bool = True
    # True when the resolved root is the bundled synthetic demo vault (the
    # silent fallback when SB_VAULT_ROOT is unset). Answer payloads carry this
    # marker so a misconfigured client can see it is being served synthetic
    # content, not its own knowledge base.
    is_demo_vault: bool = False
    # Retrieval knobs; calibrated by the evaluation suite, not guessed.
    rrf_k: int = 60
    rrf_depth: int = 50
    semantic_floor: float = 0.55
    # Floor for query/note pairs on opposite sides of the CJK/Latin boundary;
    # lower than semantic_floor because a zh-tuned embedding model loses
    # cosine across that boundary (measured on the demo vault: true rank-1
    # cross-language hits at cos 0.43–0.53, dropped by the 0.55 floor).
    semantic_floor_cross: float = 0.42
    semantic_min_tokens: int = 20
    stub_body_chars: int = 120
    stub_penalty: float = 0.5
    sensitive_paths: tuple[str, ...] = field(default_factory=tuple)


def _bundled_demo_vault() -> Path:
    """The demo vault shipped in the repository checkout.

    Anchored to this file, not to the process cwd: MCP clients (Claude Desktop
    and friends) launch the server with an arbitrary working directory, and a
    cwd-relative default crashed at startup for every one of them while the
    README documented a repo-rooted demo vault.
    """
    return Path(__file__).resolve().parents[3] / "demo-vault"


def load_settings(
    *,
    vault_root: Path | str | None = None,
    state_root: Path | str | None = None,
) -> Settings:
    default_vault = _bundled_demo_vault()
    if not default_vault.exists():
        # Installed as a wheel (only the package ships, not the repo's demo
        # vault): fall back to the historical cwd-relative default.
        default_vault = Path.cwd() / "demo-vault"
    resolved_vault = Path(
        vault_root
        or _env_path("SB_VAULT_ROOT", None)
        or _env_path("OBSIDIAN_VAULT_ROOT", None)
        or default_vault
    ).resolve()
    if not resolved_vault.exists():
        raise ConfigError(f"Vault root does not exist: {resolved_vault}")

    resolved_state = Path(
        state_root
        or _env_path("SB_STATE_ROOT", None)
        or (resolved_vault / ".secondbrain")
    ).resolve()

    db_path = _env_path("SB_RAG_DB", None) or (resolved_state / "index.db")

    # The archive directory's name is fixed by the path policy (the zone rules,
    # the scope vocabulary and the registry's archive probe all classify by the
    # same literal — see policy.ARCHIVE_DIRNAME). A different name here would
    # put archived history outside the zone rules: indexed, embedded, and
    # served in default answers. Refuse it at startup instead of letting the
    # invariant break silently.
    archive_dirname = os.environ.get("SB_ARCHIVE_DIRNAME", "").strip() or ARCHIVE_DIRNAME
    if archive_dirname.replace("\\", "/").strip("/").lower() != ARCHIVE_DIRNAME_KEY:
        raise ConfigError(
            f"SB_ARCHIVE_DIRNAME must be {ARCHIVE_DIRNAME!r} (any casing), got "
            f"{archive_dirname!r}: the archive location is fixed by the path "
            "policy so that archived history can never enter default answers"
        )

    return Settings(
        vault_root=resolved_vault,
        state_root=resolved_state,
        agent_label=os.environ.get("SB_AGENT_LABEL") or os.environ.get("OBSIDIAN_AGENT_LABEL"),
        rag_db=db_path,
        audit_log=resolved_state / "logs" / "gateway-audit.jsonl",
        lock_dir=resolved_state / "locks",
        archive_dirname=archive_dirname,
        # Whether the caller overrode the vault at all: an unset SB_VAULT_ROOT
        # silently serves the bundled synthetic demo vault, and that fallback
        # must be visible in the answers rather than only in this module.
        is_demo_vault=resolved_vault == default_vault.resolve(),
        stale_lock_seconds=_env_float("SB_STALE_LOCK_SECONDS", 300.0),
        index_rebuild_lock_stale_seconds=_env_float(
            "SB_INDEX_REBUILD_LOCK_STALE_SECONDS",
            INDEX_REBUILD_LOCK_STALE_SECONDS_DEFAULT,
        ),
        semantic_enabled=_env_bool("SB_RAG_SEMANTIC", True),
        embed_model=os.environ.get("SB_RAG_MODEL", "BAAI/bge-small-zh-v1.5"),
        embed_batch=_env_int("SB_RAG_EMBED_BATCH", 0),
        model_cache=os.environ.get("SB_RAG_MODEL_CACHE") or None,
        prewarm=_env_bool("SB_RAG_PREWARM", True),
        rrf_k=_env_int("SB_RRF_K", 60, minimum=1),
        rrf_depth=_env_int("SB_RRF_DEPTH", 50, minimum=1),
        semantic_floor=_env_float("SB_SEMANTIC_FLOOR", 0.55),
        semantic_floor_cross=_env_float("SB_SEMANTIC_FLOOR_CROSS", 0.42),
        semantic_min_tokens=_env_int("SB_SEMANTIC_MIN_TOKENS", 20),
        stub_body_chars=_env_int("SB_STUB_BODY_CHARS", 120),
        stub_penalty=_env_float("SB_STUB_PENALTY", 0.5),
        sensitive_paths=tuple(
            part.strip()
            for part in os.environ.get("SB_SENSITIVE_PATHS", "").split(";")
            if part.strip()
        ),
    )
