"""Embedding provider abstraction and the offline fastembed implementation.

The production gateway embedded by spawning a long-lived Python child from Node
and exchanging newline-delimited JSON with **no request ids**. Any timeout left a
late response that could be consumed by the next request; the only mitigation
was killing the process. In a single-language implementation that entire class
of defect disappears — the provider is a plain callable.

The provider is an abstraction because a model swap is the expected next step:
the production pilot found this model weak across the Chinese/English boundary.
A swap must invalidate the index, so every vector carries a fingerprint.
"""

from __future__ import annotations

import hashlib
import importlib.util
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:  # annotations only; numpy stays an optional runtime dependency
    import numpy as np

# No module-level numpy import: this package sits on the stdio entry's import
# path, and the declared dependency set makes numpy optional (the `semantic`
# extra). A lexical-only install must be able to import — and therefore boot —
# the gateway. Every function that touches numpy imports it locally; the only
# call paths that reach them require a real embedding backend, which itself
# depends on numpy.


class EmbedderUnavailable(RuntimeError):
    """The embedding backend could not be loaded."""


@dataclass(frozen=True, slots=True)
class ModelInfo:
    name: str
    dim: int
    revision: str
    prefix_scheme: str

    @property
    def fingerprint(self) -> str:
        material = f"{self.name}|{self.dim}|{self.revision}|{self.prefix_scheme}"
        return hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]


class Embedder(Protocol):
    @property
    def info(self) -> ModelInfo: ...

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_query(self, text: str) -> np.ndarray: ...


def _normalize(matrix):
    import numpy as np

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


# Dimensions of the models the gateway can name without loading ONNX. The
# table only decides whether construction may skip the model load — never
# what gets stored: _ensure_model re-probes the real dim after the session
# loads and refuses a mismatch, because a wrong entry here would change the
# ModelInfo fingerprint and make Indexer._reconcile_model drop every stored
# vector. Entries verified against fastembed 0.9.0's shipped catalog and the
# production model cache (2026-11-22: bge-small-zh-v1.5 probed dim = 512).
_KNOWN_MODEL_DIMS: dict[str, int] = {
    "BAAI/bge-small-en": 384,
    "BAAI/bge-small-en-v1.5": 384,
    "BAAI/bge-small-zh-v1.5": 512,
    "intfloat/multilingual-e5-large": 1024,
}


class FastEmbedEmbedder:
    """Offline embeddings via fastembed/ONNX, loaded lazily on first vector use.

    Importing fastembed pulls onnxruntime (measured ~0.9 s), and the eager
    constructor loaded the model and ran a dimension probe at gateway boot —
    a cost every session paid even when it never ran a hybrid query. For a
    known model, construction resolves ModelInfo from the dims table instead,
    which keeps the fingerprint byte-identical to the eager path, and the
    fastembed import, the ONNX session, and the probe all move to the first
    encode call. A failed lazy load is sticky (``degraded_reason``): the
    process keeps answering lexically instead of re-attempting a doomed load
    on every rebuild. Missing fastembed still fails at construction, so the
    stdio adapter's eager fallback and its degraded_reason keep working.
    """

    def __init__(
        self,
        model_name: str,
        *,
        cache_dir: str | None = None,
        batch_size: int = 0,
        threads: int | None = 2,
    ):
        if importlib.util.find_spec("fastembed") is None:
            raise EmbedderUnavailable(
                "fastembed is not installed; install the 'semantic' extra"
            )
        self._name = model_name
        self._options: dict = {}
        if cache_dir:
            self._options["cache_dir"] = cache_dir
        if batch_size:
            self._options["batch_size"] = batch_size
        # onnxruntime's intra-op pool defaults to every core; two threads keep
        # an embedding pass bounded in memory without moving wall time much.
        if threads:
            self._options["threads"] = threads
        # e5-family models require the query:/passage: prefixes; bge models do not.
        self._prefixes = model_name.lower().startswith(("intfloat/", "e5"))
        self._model = None
        # Guards the lazy load. The gateway is single-threaded per request, but
        # the prewarm thread (adapters/mcp_stdio.py) and the first query can
        # race for the same ONNX session: without the lock both callers
        # construct one, doubling peak RSS and the load time. Double-checked
        # in _ensure_model so the fast path stays lock-free once loaded.
        self._model_lock = threading.Lock()
        # Why the last lazy load failed, if it did. Sticky: once set, every
        # later encode raises the same reason without retrying the load.
        self.degraded_reason: str | None = None
        known_dim = _KNOWN_MODEL_DIMS.get(model_name)
        self._info: ModelInfo | None = (
            ModelInfo(
                name=model_name,
                dim=known_dim,
                revision="fastembed",
                prefix_scheme="e5" if self._prefixes else "plain",
            )
            if known_dim is not None
            else None
        )

    def _ensure_model(self):
        # Fast path: no lock once the session exists, so steady-state queries
        # pay nothing for the thread-safety the first load needs.
        if self._model is not None:
            return self._model
        if self.degraded_reason is not None:
            raise EmbedderUnavailable(self.degraded_reason)
        with self._model_lock:
            # Re-check under the lock: a concurrent caller (the prewarm thread
            # or another encode) may have loaded it, or failed and made the
            # failure sticky, while this caller was waiting.
            if self._model is not None:
                return self._model
            if self.degraded_reason is not None:
                raise EmbedderUnavailable(self.degraded_reason)
            return self._load_model_locked()

    def _load_model_locked(self) -> object:
        """The single-load critical section. Caller holds ``_model_lock``."""
        try:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self._name, **self._options)
            import numpy as np

            sample = np.asarray(next(iter(self._model.embed(["dimension probe"]))))
            dim = int(sample.shape[0])
            if self._info is not None and self._info.dim != dim:
                self.degraded_reason = (
                    f"Could not load {self._name}: probed dim {dim} disagrees with"
                    f" the known-dims table entry {self._info.dim}; refusing to"
                    " build an index on a mis-declared dimension"
                )
                self._model = None
                raise EmbedderUnavailable(self.degraded_reason)
            self._info = ModelInfo(
                name=self._name,
                dim=dim,
                revision="fastembed",
                prefix_scheme="e5" if self._prefixes else "plain",
            )
        except EmbedderUnavailable:
            raise
        except Exception as error:  # model download/cache/load failures
            self.degraded_reason = f"Could not load {self._name}: {error}"
            raise EmbedderUnavailable(self.degraded_reason) from error
        return self._model

    def prewarm(self) -> bool:
        """Load the backend ahead of the first query; never raises.

        Called from a daemon thread at gateway startup (adapters/mcp_stdio.py).
        Returns True when the model is loaded (or was already), False when the
        load failed — in which case ``degraded_reason`` is set and every later
        encode raises the same sticky reason, so the prewarm failure is not
        silent. Lexical-only embedders have no model to load and no prewarm.
        """
        try:
            self._ensure_model()
        except EmbedderUnavailable:
            return False
        return True

    @property
    def info(self) -> ModelInfo:
        if self._info is None:
            # A model the dims table does not know can only be described by
            # loading it — the pre-lazy constructor always paid this.
            self._ensure_model()
        assert self._info is not None
        return self._info

    def encode_passages(self, texts: Sequence[str]):
        model = self._ensure_model()
        import numpy as np

        payload = [f"passage: {text}" for text in texts] if self._prefixes else list(texts)
        if not payload:
            return np.zeros((0, self.info.dim), dtype=np.float32)
        return _normalize(np.asarray(list(model.embed(payload)), dtype=np.float32))

    def encode_query(self, text: str):
        model = self._ensure_model()
        import numpy as np

        payload = [f"query: {text}" if self._prefixes else text]
        # Callers multiply this against an (n_chunks, dim) matrix, so the query
        # must be 1-D; fastembed returns a (1, dim) batch even for one string.
        return _normalize(np.asarray(list(model.embed(payload)), dtype=np.float32))[0]


@dataclass(slots=True)
class LexicalOnlyEmbedder:
    """Null object: keeps call sites free of ``if embedder is None``."""

    _info: ModelInfo = ModelInfo(
        name="lexical-only", dim=0, revision="none", prefix_scheme="none"
    )

    @property
    def info(self) -> ModelInfo:
        return self._info

    def encode_passages(self, texts: Sequence[str]):
        import numpy as np

        return np.zeros((0, 0), dtype=np.float32)

    def encode_query(self, text: str):
        import numpy as np

        return np.zeros((0,), dtype=np.float32)


def build_embedder(
    model_name: str,
    *,
    enabled: bool,
    cache_dir: str | None = None,
    batch_size: int = 0,
) -> Embedder:
    if not enabled:
        return LexicalOnlyEmbedder()
    return FastEmbedEmbedder(model_name, cache_dir=cache_dir, batch_size=batch_size)
