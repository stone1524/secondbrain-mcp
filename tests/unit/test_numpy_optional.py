"""The stdio entry must boot without numpy.

numpy is only an optional extra (`semantic`/`dev`), yet the entry module
imported it unconditionally at import time — a plain `pip install -e .` +
`secondbrain-mcp` crashed before the server started. The imports now live
inside the functions that need them; this test proves the lexical-only boot in
a subprocess where numpy cannot be imported at all."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

_BLOCK_NUMPY = """
import importlib.abc
import sys


class _NoNumpy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "numpy" or fullname.startswith("numpy."):
            raise ModuleNotFoundError("numpy is blocked for this test")
        return None


sys.meta_path.insert(0, _NoNumpy())

import secondbrain_mcp.adapters.mcp_stdio  # noqa: E402  (the stdio entry module)
import secondbrain_mcp.index.embed  # noqa: E402
import secondbrain_mcp.index.searcher  # noqa: E402

assert "numpy" not in sys.modules, "lexical-only boot must not import numpy"
print("lexical boot ok")
"""

# The boot test above only proves the imports succeed. The regression this
# guards against lived deeper: _lexical imported numpy *per query* for its idf
# term, so on a base install every search that hit postings crashed with
# ModuleNotFoundError even though the server had started. This script runs a
# real index-then-search round trip with numpy unimportable.
_LEXICAL_SEARCH = """
import importlib.abc
import sys
import tempfile
from pathlib import Path


class _NoNumpy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "numpy" or fullname.startswith("numpy."):
            raise ModuleNotFoundError("numpy is blocked for this test")
        return None


sys.meta_path.insert(0, _NoNumpy())

from secondbrain_mcp.index.embed import LexicalOnlyEmbedder
from secondbrain_mcp.index.indexer import index_vault
from secondbrain_mcp.index.searcher import Query, Searcher

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / "vault"
    (root / "10_Notes").mkdir(parents=True)
    (root / "10_Notes/watering.md").write_text(
        "# 浇水安排\\n\\n每周浇两次，周末检查土壤。\\n", encoding="utf-8"
    )
    db = Path(tmp) / "index.db"
    index_vault(root, db, embedder=LexicalOnlyEmbedder())
    hits, diagnostics = Searcher(db).search(Query(text="浇水 安排", mode="lexical"))
    assert hits, "a lexical search that hits postings must work without numpy"
    assert "watering" in hits[0].note
    assert "numpy" not in sys.modules
print("lexical search ok")
"""


def test_stdio_entry_module_boots_without_numpy() -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO_ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-c", _BLOCK_NUMPY],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=environment,
        cwd=REPO_ROOT,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "lexical boot ok" in result.stdout


def test_lexical_search_hits_postings_without_numpy() -> None:
    """Index and search a real note in a subprocess where numpy cannot be
    imported: the BM25 idf now uses math.log, so a base install (no semantic
    extra) can answer queries, not just boot."""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO_ROOT / "src")
    result = subprocess.run(
        [sys.executable, "-c", _LEXICAL_SEARCH],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=environment,
        cwd=REPO_ROOT,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "lexical search ok" in result.stdout


def test_normalize_still_normalizes_when_numpy_is_present() -> None:
    """The refactored local imports must not change behaviour on a normal
    install (numpy available via the semantic extra)."""
    import numpy as np

    from secondbrain_mcp.index.embed import _normalize

    matrix = np.asarray([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normalized = _normalize(matrix)
    assert abs(float(normalized[0][0]) - 0.6) < 1e-6
    assert abs(float(normalized[0][1]) - 0.8) < 1e-6
    # The zero row must not divide by zero.
    assert float(normalized[1][0]) == 0.0 and float(normalized[1][1]) == 0.0


def test_lexical_embedder_still_produces_arrays() -> None:
    import numpy as np

    from secondbrain_mcp.index.embed import LexicalOnlyEmbedder

    embedder = LexicalOnlyEmbedder()
    assert embedder.encode_passages(["x"]).shape == (0, 0)
    assert embedder.encode_query("x").shape == (0,)
    assert isinstance(embedder.encode_query("x"), np.ndarray)
