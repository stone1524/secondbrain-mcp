"""Hybrid retrieval: BM25 over a posting list, cosine over a vector matrix, RRF fusion.

Why RRF instead of the production formula
-----------------------------------------
Production scored ``lexical + cosine * 2``. Measured lexical scores ran 3–35 and
cosine 0–1, so the vector channel could contribute at most 2 points against a
channel that routinely produced 14. The vector side could never change the
ordering — which is exactly what the probe found: in 11 of 11 queries where both
engines returned the note, the hybrid and the keyword-only search produced
*identical* ranks. Reciprocal Rank Fusion compares positions, not magnitudes, so
neither channel can swamp the other by scale.

Why the gates
-------------
On a 22-document live corpus, near-empty persona placeholders sat close to the
corpus centroid. With lexical score 0 they still entered the candidate set
through cosine alone and out-ranked substantive notes on unrelated queries. Two
gates remove that: a semantic-only hit must clear a similarity floor (calibrated
per query/note language pair — a zh-tuned model loses cosine across the zh/en
boundary, so cross-language pairs face a lower floor) and a minimum token count
(measured at note granularity — a section-split note is substantive as a whole),
and a near-empty body is down-weighted.
"""

from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from ..core.errors import GatewayError
from ..core.policy import (
    Zone,
    archive_scope_requested,
    read_allowed,
    scope_prefixes_allows,
    zone_of,
)
from .embed import Embedder, LexicalOnlyEmbedder
from .schema import SCHEMA_VERSION, connect, get_meta, initialize
from .text import cjk_ratio

# numpy is imported inside the methods that use it, not here: this module is on
# the stdio entry's import path, and a lexical-only install (no numpy) must be
# able to boot the server *and answer queries*. Only the vector paths
# (_load_vectors, _semantic) need numpy — they cannot run without an embedding
# backend, which itself requires the semantic extra. BM25's idf deliberately
# uses math.log so the lexical path never touches numpy at all.

BM25_K1 = 1.2
BM25_B = 0.75
PHRASE_BONUS = 0.5
CANDIDATE_LIMIT = 200

# Conversational wrappers users actually type around a note's name. Stripping
# them recovers the *core* being asked for: 「关于X的内容」 and 「那篇讲X的笔记」
# are X, and "what does my note say about X" is X. The forensic evidence: every
# paraphrase/vague case lost rank-1 had its exact title inside such a wrapper,
# while a long note that merely *mentions* the title won on raw accumulation.
_QUERY_WRAPPERS = (
    re.compile(r"^关于(?P<core>.+?)的(?:内容|记录|笔记|说明|介绍)$"),
    re.compile(r"^那篇讲(?P<core>.+?)的笔记$"),
    re.compile(r"^那篇(?P<core>.+?)的笔记$"),
    re.compile(r"^what does my note say about (?P<core>.+)$", re.IGNORECASE),
)


def query_cores(text: str) -> list[str]:
    """The query plus each wrapper-stripped variant, longest-first unchanged.

    Kept as a module function so tests can pin the stripping table directly;
    this is retrieval behavior, not per-call state."""
    cores = [text]
    stripped = text.strip()
    for pattern in _QUERY_WRAPPERS:
        match = pattern.match(stripped)
        if match:
            core = match.group("core").strip()
            if core:
                cores.append(core)
    return cores


# Everything non-alphanumeric in one character class. CPython's ``\w`` is
# exactly ``str.isalnum()`` plus the underscore, so ``[\W_]`` is precisely the
# complement the old per-character generator kept — identical output, one
# C-level substitution instead of a Python loop over every character. The key
# is computed for the query itself on every search, for the structural fields
# and for each candidate chunk's body once per index state (the memos below),
# so it stays on the C side.
_NON_ALNUM = re.compile(r"[\W_]+")


def phrase_key(value: str) -> str:
    """Punctuation-free, lower-case comparison key of a title, stem or body."""
    return _NON_ALNUM.sub("", value.lower())


def _struct_text_key(memo: dict[str, str], value: str) -> str:
    """phrase_key() of an identity field (document title or section heading).

    These strings are per-index constants, and the scoring loop asks for the
    same few thousand of them on every query; the regex sweep used to run again
    for each of them on each query. A plain dict rather than
    functools.lru_cache: the memo is cleared wholesale when the index state
    changes, and the loop's calls are already keyed by the varchar it was
    called with.
    """
    cached = memo.get(value)
    if cached is None:
        cached = phrase_key(value)
        memo[value] = cached
    return cached


def _struct_stem_key(memo: dict[str, str], note: str) -> str:
    """phrase_key() of the note's file stem, memoized per note path.

    The stem used to come from ``Path(note).stem`` — a pathlib construction per
    candidate note per query. ``stem_of`` reproduces pathlib's rule exactly
    (strip the last suffix; a leading dot is not a suffix, so ".bashrc" is its
    own stem), pinned by tests/unit/test_search_hot_path.py's stem-parity test.
    """
    cached = memo.get(note)
    if cached is None:
        cached = phrase_key(stem_of(note))
        memo[note] = cached
    return cached


# The joined-bodies key is cut at this many characters before keying — the
# same bound the scoring loop applied inline (searcher's phrase-rescue level 2).
BODY_KEY_WINDOW = 8000


def _struct_body_key(
    memo: dict[str, str], chunk_ids: list[str], bodies: list[str]
) -> str:
    """``phrase_key(" ".join(bodies)[:BODY_KEY_WINDOW])``, the exact expression
    the scoring loop ran inline, reassembled from per-chunk keys.

    phrase_key deletes non-alphanumeric characters, so it distributes over a
    join whose separator carries none: the key of the join is the
    concatenation of the parts' keys. Each matched chunk's key is therefore
    memoized per chunk id — a per-index constant, like the title/stem memos —
    and the joined key is rebuilt from them, byte-identical to the inline
    expression including the [:8000] cut, which lands inside at most one
    chunk; that chunk's prefix key is computed fresh (its full key is stored
    when some query includes it whole). Memoizing per *note* instead would be
    wrong: the matched-chunk set is query-dependent, so a note reached through
    different sections by two queries would serve the first query's body key
    to the second and move phrase_level=2 verdicts.
    """
    parts: list[str] = []
    start = 0
    for chunk_id, content in zip(chunk_ids, bodies, strict=True):
        if start >= BODY_KEY_WINDOW:
            break
        room = BODY_KEY_WINDOW - start
        if len(content) <= room:
            cached = memo.get(chunk_id)
            if cached is None:
                cached = phrase_key(content)
                memo[chunk_id] = cached
            parts.append(cached)
        else:
            parts.append(phrase_key(content[:room]))
        start += len(content) + 1
    return "".join(parts)


def stem_of(note: str) -> str:
    """``PurePosixPath(note).stem`` without building a Path (hot path).

    Vault paths are always vault-relative POSIX strings, so the pure-POSIX
    rule is the right one and Windows separators never appear. pathlib takes a
    suffix only when the last dot has something on *both* sides of it
    (``0 < i < len(name) - 1``), so ".bashrc", ".md" and "trailing." keep their
    whole name and "x.tar.gz" becomes "x.tar". Both conditions are pinned by
    the stem-parity test.
    """
    name = note.rsplit("/", 1)[-1]
    if not name or name == ".":
        # "a/" and "a/." are directories, not note paths; the index never
        # stores one, but a caller holding a stray string must still get
        # pathlib's answer rather than a different one.
        from pathlib import PurePosixPath

        return PurePosixPath(note).stem
    head, dot, tail = name.rpartition(".")
    return head if dot and head and tail else name


@dataclass(slots=True)
class Hit:
    note: str
    heading: str | None
    excerpt: str
    content_hash: str | None
    updated_at: str | None
    score: float
    lexical_score: float
    semantic_score: float
    lexical_rank: int | None
    semantic_rank: int | None
    matched_terms: list[str]
    trust: str = "untrusted_note"

    def as_dict(self) -> dict:
        return {
            "note": self.note,
            "heading": self.heading,
            "excerpt": self.excerpt,
            "content_hash": self.content_hash,
            "updated_at": self.updated_at,
            "score": round(self.score, 6),
            "lexical_score": round(self.lexical_score, 6),
            "semantic_score": round(self.semantic_score, 6),
            "lexical_rank": self.lexical_rank, "semantic_rank": self.semantic_rank,
            "matched_terms": self.matched_terms,
            "trust": self.trust,
        }


@dataclass(frozen=True, slots=True)
class Query:
    text: str
    prefixes: tuple[str, ...] = ()
    include_archive: bool = False
    limit: int = 8
    mode: str = "hybrid"  # hybrid | lexical
    filters: dict | None = None
    include_superseded: bool = False


@dataclass(frozen=True, slots=True)
class SearchDiagnostics:
    scope_reason: str
    lexical_candidates: int
    semantic_candidates: int
    semantic_enabled: bool
    gates_applied: tuple[str, ...]
    # Embedding rows the vector loader refused, in `name:dropped=N` form like
    # the gates: rows whose dim does not fit the uniform matrix, and rows
    # carrying a fingerprint other than the index's declared model. Empty on
    # a healthy library; never silently averaged (schema.py's promise).
    vectors_dropped: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {
            "scope_reason": self.scope_reason,
            "lexical_candidates": self.lexical_candidates,
            "semantic_candidates": self.semantic_candidates,
            "semantic_enabled": self.semantic_enabled,
            "gates_applied": list(self.gates_applied),
            "vectors_dropped": list(self.vectors_dropped),
        }


class Searcher:
    def __init__(
        self,
        db_path: Path | str,
        *,
        embedder: Embedder | None = None,
        rrf_k: int = 60,
        rrf_depth: int = 50,
        semantic_floor: float = 0.55,
        semantic_floor_cross: float = 0.42,
        semantic_min_tokens: int = 20,
        stub_body_chars: int = 120,
        stub_penalty: float = 0.5,
    ):
        self.db_path = Path(db_path)
        self.embedder = embedder or LexicalOnlyEmbedder()
        self.rrf_k = rrf_k
        self.rrf_depth = rrf_depth
        self.semantic_floor = semantic_floor
        # Floor for query/note pairs on opposite sides of the CJK/Latin
        # boundary; see _apply_semantic_gates for why it is lower.
        self.semantic_floor_cross = semantic_floor_cross
        self.semantic_min_tokens = semantic_min_tokens
        self.stub_body_chars = stub_body_chars
        self.stub_penalty = stub_penalty
        self._cache: dict = {
            "key": None,
            "matrix": None,
            "ids": None,
            "paths": None,
            "paths_by_chunk": None,
            "dropped": (),
        }
        # Corpus statistics (document count, prose length average, per-note body
        # sizes) are query-independent; caching them per index state keeps three
        # whole-chunks-table scans off every query. The key is
        # (schema_version, generation): generation alone is NOT monotonic —
        # initialize(force=True) drops the meta table (schema.py) and the
        # counter restarts at 1, so a long-lived Searcher would keep serving
        # the previous index's stats across a force rebuild that lands on the
        # same number. Every force rebuild runs DDL, which bumps
        # schema_version; every incremental rebuild bumps generation; reads
        # bump neither (verified: key 12/'1' → 30/'1' across force, 30/'1' →
        # 30/'2' incremental, unchanged without writes).
        # Separate dict because _load_vectors replaces self._cache wholesale.
        self._stats_cache: dict = {
            "key": None,
            "document_count": 1,
            "all_doc_count": 1,
            "average_body": 1.0,
            "note_bodies": None,
            "note_tokens": None,
        }
        # Phrase-rescue keys of the *structural* fields (document title, file
        # stem, section heading) and of every candidate chunk's body, memoized
        # per index state. These are properties of the index, not of the
        # query, yet the scoring loop recomputed them for every candidate note
        # on every search: three phrase_key() sweeps per note plus a pathlib
        # ``Path(note).stem`` construction apiece, and a fourth sweep over the
        # joined matched-chunk bodies. All are now computed once per index
        # state. Values are produced by the *same* expressions the loop used
        # inline, so the memo cannot introduce a different key.
        # Same key discipline as _stats_cache: (schema_version, generation),
        # so a rebuild invalidates it and a force rebuild landing on the same
        # generation number still does (it bumps schema_version via DDL).
        self._struct_cache: dict = {
            "key": None,
            "text": {},
            "stem": {},
            "body": {},
        }
        self._superseded_cache: dict = {
            "key": None,
            "map": {},
        }

    # ---------- public ----------

    def search(self, query: Query) -> tuple[list[Hit], SearchDiagnostics]:
        # Single connection: guard and initialize on one handle.
        connection = _open_guarded_connection(self.db_path)
        try:
            generation = self._generation(connection)
            tokens = self._tokenize(query.text)
            scope, filter_hits = _prepare_scope_and_filter_only(connection, self, generation, query, tokens)
            if not tokens:
                return filter_hits, SearchDiagnostics(
                    scope_reason=_scope_reason_for(query, bool(query.filters)),
                    lexical_candidates=len(filter_hits),
                    semantic_candidates=0,
                    semantic_enabled=False,
                    gates_applied=(),
                )
            note_bodies = self._note_bodies(connection, generation)
            wants_archive = archive_scope_requested(
                list(query.prefixes), include_archive=query.include_archive
            )
            lexical = self._lexical(
                connection,
                query.text,
                tokens,
                scope,
                note_bodies=note_bodies,
                generation=generation,
                wants_archive=wants_archive,
            )
            semantic_enabled = query.mode == "hybrid" and not isinstance(
                self.embedder, LexicalOnlyEmbedder
            )
            semantic = (
                self._semantic(connection, generation, query.text, scope)
                if semantic_enabled
                else []
            )
            gates: list[str] = []
            if semantic_enabled:
                # Script verdicts are computed once per query (the query text)
                # and once per candidate (its chunk content) inside the gates;
                # a pair on opposite sides of the CJK/Latin boundary faces the
                # lower cross-language floor.
                query_is_cjk = cjk_ratio(query.text) >= 0.5
                note_tokens = self._note_token_totals(connection, generation)
                semantic, gates = self._apply_semantic_gates(
                    semantic, query_is_cjk=query_is_cjk, note_tokens=note_tokens
                )
            hits = self._fuse(lexical, semantic, scope, query, note_bodies)
            reason = (
                "explicit_prefixes"
                if query.prefixes
                else ("include_archive" if query.include_archive else "default")
            )
            # When the semantic channel ran, _load_vectors refreshed the cache
            # for this exact index state, so its drop counts describe the
            # library this query saw. A lexical-only query never loads vectors
            # and reports nothing.
            vectors_dropped = self._cache.get("dropped", ()) if semantic_enabled else ()
            return hits, SearchDiagnostics(
                scope_reason=reason,
                lexical_candidates=len(lexical),
                semantic_candidates=len(semantic),
                semantic_enabled=semantic_enabled,
                gates_applied=tuple(gates),
                vectors_dropped=vectors_dropped,
            )
        finally:
            connection.close()

    # ---------- scope ----------

    def _scope(self, query: Query) -> callable:
        prefixes = list(query.prefixes)
        wants_archive_zone = archive_scope_requested(prefixes, include_archive=query.include_archive)

        def allowed(note: str) -> bool:
            zone = zone_of(note)
            if zone is Zone.PRIVATE:
                return False
            if zone is Zone.GENERATED:
                # Generated aggregates (audit, candidates, index-of-index) are
                # never answers, and the index never writes rows for them
                # (policy: IndexDecision.SKIP). This branch used to admit them
                # on any explicit prefix or include_archive — a scope verdict
                # with no candidates behind it, so a caller naming the note
                # got a silent zero while the scope claimed to have allowed it
                # (the same defect shape the archive branch below fixed for
                # 98_Archive rows). Scope now matches index capability; find a
                # generated note by name through note_read / note_list.
                return False
            if zone is Zone.ARCHIVE:
                # Folded comparison: `include_archive` used to be a lie because
                # the indexer never wrote archive rows at all, and a raw
                # startswith missed `98_archive` spelled in lower case.
                return wants_archive_zone
            if prefixes:
                return scope_prefixes_allows(note, prefixes)
            # The zone is STANDARD, LEXICAL_ONLY or AUXILIARY here — exactly
            # the set policy.in_default_scope admits — so the old
            # ``in_default_scope(note)`` call re-walked the zone rules just to
            # re-derive the verdict this branch already holds: two zone_of
            # walks per verdict on the hottest line of the lexical loop. One
            # is enough; the prefixes branch keeps policy's own prefix
            # matching (its read_allowed re-check is the price of not
            # duplicating the folding rules here).
            return True

        return allowed

    # ---------- lexical ----------

    def _lexical(
        self,
        connection: sqlite3.Connection,
        text: str,
        tokens: list[str],
        allowed,
        *,
        note_bodies: dict[str, int],
        generation: int = 0,
        wants_archive: bool = False,
    ) -> list[dict]:
        placeholders = ",".join("?" for _ in tokens)
        # Two bounded fetches instead of a per-posting three-table join.
        # Phase 1 reads one tiny row per (chunk, term) posting — the join it
        # replaces repeated every chunk and document B-tree lookup, and their
        # columns, once per matching term. Phase 2 (below) reads each matched
        # chunk's row exactly once, content included. Both stay placeholder-
        # only with bound parameters.
        postings_rows = connection.execute(
            "SELECT chunk_id, term, tf FROM postings"
            f" WHERE term IN ({placeholders})",
            tuple(tokens),
        ).fetchall()
        if not postings_rows:
            return []

        # One row per matched chunk, every column the scorer and the excerpt
        # need, exactly once. The subquery mirrors phase 1's postings filter,
        # so the chunk set is determined in SQL — no id round trip through
        # Python and no parameter-count bound on vault size. The active
        # filters live here rather than in phase 1: a posting whose chunk or
        # document is retired drops out of this join, and phase 1 rows
        # without a chunk below are skipped for scoring *and* for df — the
        # same rows the old per-posting join excluded. (A chunk retired by a
        # rebuild committing between the two statements drops out the same
        # way.)
        chunk_rows = connection.execute(
            "SELECT c.id, c.path, c.ordinal, c.heading, c.title, c.token_count,"
            " c.body_chars, c.content, d.content_hash, d.updated_at"
            " FROM chunks c"
            " JOIN documents d ON d.path = c.path AND d.active = 1"
            " WHERE c.active = 1 AND c.id IN"
            f" (SELECT chunk_id FROM postings WHERE term IN ({placeholders}))",
            tuple(tokens),
        ).fetchall()
        chunk_by_id = {chunk_row["id"]: chunk_row for chunk_row in chunk_rows}
        if not chunk_by_id:
            return []

        # The old per-posting join delivered its rows note-major — (path,
        # chunk ordinal, IN-list position), verified empirically against the
        # join it replaces — and downstream behavior is order-sensitive in
        # three quiet ways: which chunk's heading feeds the phrase-rescue
        # struct, which chunk's content becomes the excerpt, and the
        # floating-point summation order of the BM25 accumulation. Phase 1's
        # index scan is term-major instead, so the old order is restored
        # here, explicitly, before anything consumes these rows.
        token_position = {token: position for position, token in enumerate(tokens)}
        ordered_postings = sorted(
            (
                row
                for row in postings_rows
                if row["chunk_id"] in chunk_by_id
            ),
            key=lambda row: (
                chunk_by_id[row["chunk_id"]]["path"],
                chunk_by_id[row["chunk_id"]]["ordinal"],
                token_position[row["term"]],
            ),
        )

        # N counts *active* documents only (counting retired chunks inflated it
        # and skewed idf toward zero on vaults with churn), and length
        # normalization uses real prose only (file stubs are a handful of tokens
        # each and otherwise crush the average toward zero). Both are functions
        # of the index alone — see _corpus_stats for the index-state-keyed
        # cache that keeps them off the per-query SQL path. search() primed the
        # cache via _note_bodies before this call, so this is normally a hit.
        default_doc_count, average_body, _note_bodies_map, _note_tokens_map = (
            self._corpus_stats(connection, generation)
        )
        document_count = (
            self._stats_cache.get("all_doc_count", default_doc_count)
            if wants_archive
            else default_doc_count
        )
        verdicts: dict[str, bool] = {}
        documents_by_term: dict[str, set[str]] = {}
        for row in ordered_postings:
            note = chunk_by_id[row["chunk_id"]]["path"]
            if note not in verdicts:
                verdicts[note] = allowed(note)
            if not verdicts[note]:
                continue
            documents_by_term.setdefault(row["term"], set()).add(note)
        document_frequency = {
            term: len(paths) for term, paths in documents_by_term.items()
        }

        # A note's own title is usually stored with hyphens while a user retypes it
        # with punctuation ("（", "·", spaces). Comparing raw substrings misses
        # exactly the queries that name the note most precisely, so the phrase
        # test runs on a punctuation-free form of both sides (module-level
        # ``phrase_key``).
        # Stub detection must look at the *note*, not the matched section: the
        # production attractor was a persona file that is empty everywhere. A
        # substantive note with one small section (「背景」 at 61 chars) is not
        # a stub, but the chunk-level test halved its won rank anyway.
        # note_bodies is computed once per search and passed in (search() also
        # hands the same map to _fuse); computing it here too scanned the whole
        # chunks table twice per query for identical data.
        full_key = phrase_key(text)
        # A wrapper-stripped core earns the phrase rescue only if it is long
        # enough to be a *name* rather than a stopword fragment — and "long
        # enough" is script-dependent. Four Latin characters are still noise
        # territory ("the", "ab"), but two hanzi already form a word and
        # three a complete note title. The fixed ≥4 bar silently excluded
        # every 2–3 character Chinese title: "what does my note say about
        # 观察点" lost rank-1 to a longer note that merely mentions the title
        # (0.0159) while the stub-penalized title holder sat at 0.0082 with
        # no rescue available to it.
        core_keys = [
            phrase_key(core)
            for core in query_cores(text)
            if core != text
            and len(phrase_key(core)) >= (2 if cjk_ratio(core) > 0 else 4)
        ]
        # Per-document identity fields: the H1 title and the file stem — what
        # the user *named*, not what a section happens to discuss. A long
        # meta-review that quotes another note's title in its body has zero
        # identity match; the note that is that title has one. The forensic
        # pattern driving this split: a cross-referencing note won 6 of 11
        # lost cases by accumulating per-chunk BM25 while the title-holder
        # failed the old body-only phrase test.
        # ``allowed`` walks the zone policy per note; called once per posting
        # row it re-ran the same walk thousands of times per query for a few
        # hundred distinct notes. It is pure in the note path (``prefixes`` and
        # ``include_archive`` are fixed for this call), so one verdict per note
        # is enough.
        best: dict[str, dict] = {}
        # The identity fields below are properties of the *index*, not of
        # this query, yet each was recomputed for every candidate note on every
        # search: one ``Path(note).stem`` construction plus two phrase_key()
        # sweeps per candidate note — and, in the level-2 rescue, a fourth
        # sweep over up to 8000 joined body characters apiece — i.e. work
        # proportional to the posting list, once per query instead of once per
        # index state. All three memos are keyed by the index state
        # _corpus_stats just resolved, so they cannot serve keys from a
        # previous build, and every value is produced by exactly the
        # expression that was inline here — no key changes shape. Sizes are
        # bounded by the index's distinct notes, titles, headings and chunks.
        text_keys, stem_keys = self._struct_memos(connection, generation)
        body_keys = self._body_keys(connection, generation)

        for row in ordered_postings:
            chunk_row = chunk_by_id[row["chunk_id"]]
            note = chunk_row["path"]
            if note not in verdicts:
                verdicts[note] = allowed(note)
            if not verdicts[note]:
                continue
            term = row["term"]
            frequency = int(row["tf"])
            df = max(1, document_frequency.get(term, 1))
            # math.log, not numpy: a base install (no semantic extra) must be
            # able to answer every lexical query, and this loop is the hottest
            # line in it. numpy buys nothing here — the argument is a scalar.
            idf = math.log(1 + (document_count - df + 0.5) / (df + 0.5))
            length_ratio = chunk_row["body_chars"] / average_body
            score = idf * (
                frequency * (BM25_K1 + 1)
            ) / (frequency + BM25_K1 * (1 - BM25_B + BM25_B * length_ratio))
            entry = best.get(note)
            if entry is None:
                entry = {
                    "note": note,
                    "heading": chunk_row["heading"],
                    "chunks": [],
                    "chunk_seen": set(),
                    "token_count": int(chunk_row["token_count"]),
                    "body_chars": int(chunk_row["body_chars"]),
                    "lexical": 0.0,
                    "matched": set(),
                    "struct": {
                        _struct_text_key(text_keys, chunk_row["title"]),
                        _struct_stem_key(stem_keys, note),
                        _struct_text_key(text_keys, chunk_row["heading"] or ""),
                    },
                    "bodies": [],
                    "note_body": 0,
                }
                best[note] = entry
            entry["lexical"] += float(score)
            entry["matched"].add(term)
            if row["chunk_id"] not in entry["chunk_seen"]:
                entry["chunk_seen"].add(row["chunk_id"])
                entry["chunks"].append(row["chunk_id"])
            entry["note_body"] = note_bodies.get(note, entry["body_chars"])

        if not best:
            return []

        # The first-seen chunk supplies the excerpt fields — the posting row
        # that created the entry named the same chunk the old join's first
        # row carried; ``bodies`` holds each matched chunk exactly once.
        # Every chunk recorded here came out of chunk_by_id, so ``first is
        # None`` cannot happen; the guard stays because the guard is free.
        for entry in best.values():
            first = None
            bodies: list[str] = []
            for chunk_id in entry["chunks"]:
                chunk_row = chunk_by_id.get(chunk_id)
                if chunk_row is None:
                    continue
                if first is None:
                    first = chunk_row
                bodies.append(chunk_row["content"])
            entry["content"] = first["content"] if first is not None else ""
            entry["content_hash"] = first["content_hash"] if first is not None else None
            entry["updated_at"] = first["updated_at"] if first is not None else None
            entry["bodies"] = bodies

        for entry in best.values():
            # BM25 is length-normalized, so a whole-title query against a long
            # chunk can score below a short note sharing one token. A phrase hit
            # against a note's *name* is unambiguous evidence and must outrank
            # that noise; a phrase hit inside body text is weaker evidence.
            # Levels: 0 = whole query is (inside) the title/stem;
            # 1 = wrapper-stripped core is; 2 = whole query appears in body.
            struct = {key for key in entry["struct"] if key}
            body_key = _struct_body_key(body_keys, entry["chunks"], entry["bodies"])
            level = 3
            if full_key and full_key in struct:
                level = 0
            elif full_key and any(core in struct for core in core_keys):
                level = 1
            elif full_key and full_key in body_key:
                level = 2
            entry["phrase_level"] = level
            entry["exact_phrase"] = level <= 1

        ranked = sorted(
            best.values(),
            key=lambda item: (item["phrase_level"], -item["lexical"], item["note"]),
        )
        for rank, entry in enumerate(ranked):
            entry["lexical_rank"] = rank
        return ranked[:CANDIDATE_LIMIT]

    # ---------- semantic ----------

    def _corpus_stats(
        self, connection: sqlite3.Connection, generation: int | None = None
    ) -> tuple[int, float, dict[str, int], dict[str, int]]:
        """One per-index-state snapshot of the query-independent corpus
        numbers: (active document count, prose length average, per-note body
        sizes, per-note token totals).

        N counts *active* documents only — counting retired chunks inflated it
        and skewed idf toward zero on vaults with churn. Length normalization
        uses real prose only: file stubs are a handful of tokens each and
        otherwise crush the average toward zero. The per-note body sizes feed
        stub detection; the per-note token totals feed the semantic gate's
        note-granularity substance test — both come out of the same single
        GROUP BY scan. Together these were three whole-chunks-table scans on
        every query. ``generation`` participates in the cache key (None
        recomputes, for callers with no generation at hand); see __init__ for
        why schema_version rides along. All four values populate in one shot
        so a half-filled cache for the current state can never be mistaken
        for a complete one.
        """
        key = None
        if generation is not None:
            key = (
                connection.execute("PRAGMA schema_version").fetchone()[0],
                generation,
            )
            if self._stats_cache.get("key") == key:
                stats = self._stats_cache
                return (
                    stats["document_count"],
                    stats["average_body"],
                    stats["note_bodies"],
                    stats["note_tokens"],
                )
        per_note = {
            row["path"]: (
                int(row["body"] or 0),
                int(row["tokens"] or 0),
                int(row["nonzero_chunks"] or 0),
            )
            for row in connection.execute(
                "SELECT path, SUM(body_chars) AS body, SUM(token_count) AS tokens,"
                " SUM(CASE WHEN body_chars > 0 THEN 1 ELSE 0 END) AS nonzero_chunks"
                " FROM chunks WHERE active = 1 GROUP BY path"
            ).fetchall()
        }
        all_doc_count = len(per_note) or 1
        default_doc_count = (
            sum(1 for path in per_note if zone_of(path) is not Zone.ARCHIVE) or 1
        )
        # Exclude FileIndex stubs (LEXICAL_ONLY) and archived history from prose
        # length normalization so hundreds of 50-char stubs cannot crush
        # average_body and over-penalize real prose notes in BM25.
        prose_chars = 0
        prose_chunks = 0
        non_archive_chars = 0
        non_archive_chunks = 0
        all_chars = 0
        all_chunks = 0
        for path, (body, _tokens, nonzero) in per_note.items():
            zone = zone_of(path)
            all_chars += body
            all_chunks += nonzero
            if zone is not Zone.ARCHIVE:
                non_archive_chars += body
                non_archive_chunks += nonzero
                if zone is not Zone.LEXICAL_ONLY and body >= self.stub_body_chars:
                    prose_chars += body
                    prose_chunks += nonzero
        if prose_chunks > 0:
            average_body = max(1.0, prose_chars / prose_chunks)
        elif non_archive_chunks > 0:
            average_body = max(1.0, non_archive_chars / non_archive_chunks)
        else:
            average_body = max(1.0, all_chars / max(all_chunks, 1))
        note_bodies = {path: body for path, (body, _tokens, _nz) in per_note.items()}
        note_tokens = {path: tokens for path, (_body, tokens, _nz) in per_note.items()}
        if generation is not None:
            self._stats_cache = {
                "key": key,
                "document_count": default_doc_count,
                "all_doc_count": all_doc_count,
                "average_body": average_body,
                "note_bodies": note_bodies,
                "note_tokens": note_tokens,
            }
        return default_doc_count, average_body, note_bodies, note_tokens

    def _note_bodies(
        self, connection: sqlite3.Connection, generation: int | None = None
    ) -> dict[str, int]:
        """Per-note total body size over active chunks (third of the snapshot)."""
        return self._corpus_stats(connection, generation)[2]

    def _struct_state(
        self, connection: sqlite3.Connection, generation: int
    ) -> dict:
        """The per-index-state memo table (title/stem/body key memos).

        Keyed exactly like _stats_cache — (PRAGMA schema_version, generation) —
        because the values are derived from rows that a rebuild rewrites:
        generation alone is not monotonic (a force rebuild restarts the counter
        at 1), while every force rebuild runs DDL and bumps schema_version. A
        read bumps neither, so the common case is one dict lookup.
        """
        key = (
            connection.execute("PRAGMA schema_version").fetchone()[0],
            generation,
        )
        if self._struct_cache.get("key") != key:
            self._struct_cache = {"key": key, "text": {}, "stem": {}, "body": {}}
        return self._struct_cache

    def _struct_memos(
        self, connection: sqlite3.Connection, generation: int
    ) -> tuple[dict[str, str], dict[str, str]]:
        """The two identity-field memos, rebuilt when the index state changes."""
        state = self._struct_state(connection, generation)
        return state["text"], state["stem"]

    def _body_keys(
        self, connection: sqlite3.Connection, generation: int
    ) -> dict[str, str]:
        """The per-chunk body-key memo, under the same state key as the
        title/stem memos (see _struct_state for why generation alone cannot
        key it)."""
        return self._struct_state(connection, generation)["body"]

    def _note_token_totals(
        self, connection: sqlite3.Connection, generation: int | None = None
    ) -> dict[str, int]:
        """Per-note total distinct tokens over active chunks (fourth of the
        snapshot).

        The semantic minimum-token gate measures *substance*, and a note split
        into short sections (a checklist, a table) is substantive as a whole
        while every one of its chunks is under the bar. Rides the same cached
        snapshot as the body sizes — no extra scan."""
        return self._corpus_stats(connection, generation)[3]

    def _superseded_map(
        self, connection: sqlite3.Connection, generation: int
    ) -> dict[str, list[str]]:
        from .graph import load_superseded_map

        key = (
            connection.execute("PRAGMA schema_version").fetchone()[0],
            generation,
        )
        if self._superseded_cache.get("key") != key:
            self._superseded_cache = {
                "key": key,
                "map": load_superseded_map(connection),
            }
        return self._superseded_cache["map"]

    def cached_superseded_map(self) -> dict[str, list[str]]:
        return dict(self._superseded_cache.get("map") or {})

    def _generation(self, connection: sqlite3.Connection) -> int:
        row = connection.execute(
            "SELECT value FROM meta WHERE key = 'generation'"
        ).fetchone()
        return int(row["value"]) if row else 0

    def _load_vectors(self, connection: sqlite3.Connection, generation: int) -> None:
        import numpy as np

        # Same key discipline as _stats_cache: generation alone is not
        # monotonic — initialize(force=True) drops the meta table (schema.py)
        # and the counter restarts at 1, so a force rebuild landing on the
        # same number would keep a long-lived Searcher on the previous
        # index's vectors, or on matrix=None cached from a lexical-only era,
        # silently disabling the semantic channel. Every force rebuild runs
        # DDL, which bumps schema_version; every incremental rebuild bumps
        # generation; neither bumps on a read.
        key = (
            connection.execute("PRAGMA schema_version").fetchone()[0],
            generation,
        )
        if self._cache.get("key") == key:
            return
        rows = connection.execute(
            "SELECT e.chunk_id, e.fingerprint, e.dim, e.vector, c.path"
            " FROM embeddings e JOIN chunks c ON c.id = e.chunk_id AND c.active = 1"
        ).fetchall()
        # What the write path refuses, the read refuses too. schema.py promises
        # a fingerprint mismatch is "refused rather than silently averaged",
        # but that refusal lived only in indexer._reconcile_model: rows that
        # reached this table another way (a rebuild that crashed under the
        # lock-stale race, a hand edit) kept whatever fingerprint and dim they
        # carried, and the old per-row check (vector.size == dim) accepted
        # every self-consistent row — one 16-dim row in an 8-dim library then
        # blew up np.vstack with an uncaught ValueError, and every search died
        # until a rebuild. The loader now anchors on what the write path
        # declared — meta.model_fingerprint, and that fingerprint's dim in
        # model_meta — and refuses the rest, reporting the counts through
        # SearchDiagnostics.vectors_dropped.
        fingerprint_row = connection.execute(
            "SELECT value FROM meta WHERE key = 'model_fingerprint'"
        ).fetchone()
        expected_fingerprint = fingerprint_row["value"] if fingerprint_row else None
        expected_dim: int | None = None
        if expected_fingerprint is not None:
            declared = connection.execute(
                "SELECT dim FROM model_meta WHERE fingerprint = ?",
                (expected_fingerprint,),
            ).fetchone()
            if declared is not None:
                expected_dim = int(declared["dim"])
        # Readable rows: self-consistent (the blob parses and agrees with its
        # own dim column) and carrying the declared fingerprint. A
        # doubly-corrupt row counts once, under the first check it fails, so
        # the dropped counts never exceed the rows actually refused. A torn
        # blob (byte length not a multiple of the float32 element size) fails
        # the first check inside np.frombuffer itself and is refused like any
        # other unusable row — before that try/except existed, its ValueError
        # escaped _load_vectors and killed every hybrid search until a
        # rebuild. The embeddings table has no STRICT constraint, so the
        # same hand edit can also leave a TEXT value in the BLOB-affinity
        # column; np.frombuffer raises TypeError for that, so both are
        # caught.
        ids: list[str] = []
        paths: list[str] = []
        vectors: list[np.ndarray] = []
        survivors: list[tuple[str, str, np.ndarray, int]] = []
        dropped_dim = 0
        dropped_fingerprint = 0
        for row in rows:
            try:
                vector = np.frombuffer(row["vector"], dtype=np.float32)
            except (ValueError, TypeError):
                dropped_dim += 1
                continue
            if vector.size != row["dim"]:
                dropped_dim += 1
                continue
            if (
                expected_fingerprint is not None
                and row["fingerprint"] != expected_fingerprint
            ):
                dropped_fingerprint += 1
                continue
            survivors.append((row["chunk_id"], row["path"], vector, row["dim"]))
        if expected_dim is None and survivors:
            # No declared dim to anchor on (model_meta row missing): the
            # majority dim among the readable rows, smallest on a tie — a
            # deterministic choice that does not depend on row order, so two
            # searchers cannot build different matrices from the same corrupt
            # library. np.vstack must never see mixed dims.
            counts: dict[int, int] = {}
            for survivor in survivors:
                counts[survivor[3]] = counts.get(survivor[3], 0) + 1
            expected_dim = min(counts, key=lambda value: (-counts[value], value))
        for chunk_id, path, vector, dim in survivors:
            if dim != expected_dim:
                dropped_dim += 1
                continue
            ids.append(chunk_id)
            paths.append(path)
            vectors.append(vector)
        matrix = np.vstack(vectors) if vectors else None
        dropped: tuple[str, ...] = ()
        if dropped_dim:
            dropped += (f"dim_mismatch:dropped={dropped_dim}",)
        if dropped_fingerprint:
            dropped += (f"fingerprint_mismatch:dropped={dropped_fingerprint}",)
        self._cache = {
            "key": key,
            "matrix": matrix,
            "ids": ids,
            "paths": paths,
            # The id -> path map is a property of this loaded state: built
            # once here, next to the two lists it zips, instead of being
            # re-zipped from them on every hybrid query.
            "paths_by_chunk": dict(zip(ids, paths, strict=True)),
            "dropped": dropped,
        }

    def _semantic(
        self,
        connection: sqlite3.Connection,
        generation: int,
        text: str,
        allowed,
    ) -> list[dict]:
        import numpy as np

        if isinstance(self.embedder, LexicalOnlyEmbedder):
            return []
        self._load_vectors(connection, generation)
        matrix = self._cache["matrix"]
        if matrix is None or not len(self._cache["ids"]):
            return []
        try:
            query_vector = self.embedder.encode_query(text)
        except Exception:  # noqa: BLE001 - degrade to lexical rather than fail the query
            return []
        if query_vector.size != matrix.shape[1]:
            return []
        similarities = matrix @ query_vector
        order = np.argsort(-similarities)
        # id -> path comes from the vector cache itself, which loaded both in
        # parallel from the same active-chunk join: the old first phase ran a
        # second query reading (id, path) for the *whole* active table on
        # every query — O(vault) per search — while at most CANDIDATE_LIMIT
        # notes can survive the loop below. Only `order` can index the cache,
        # so the mapping is exact for every chunk this loop can touch. The
        # map is materialized once per index state in _load_vectors, not
        # re-zipped here on every query.
        paths_by_chunk = self._cache["paths_by_chunk"]
        selected: list[tuple[str, float]] = []
        seen: set[str] = set()
        for index in order:
            chunk_id = self._cache["ids"][int(index)]
            path = paths_by_chunk.get(chunk_id)
            if path is None or not allowed(path) or path in seen:
                continue
            seen.add(path)
            selected.append((chunk_id, float(similarities[int(index)])))
            if len(selected) >= CANDIDATE_LIMIT:
                break
        if not selected:
            return []
        # The heavy `content` column is fetched for the (at most
        # CANDIDATE_LIMIT) selected chunks only — in one bounded IN (...)
        # query, so both metadata phases scale with the answer, not the vault.
        placeholders = ",".join("?" for _ in selected)
        meta = {
            row["id"]: row
            for row in connection.execute(
                "SELECT id, path, heading, title, content, token_count, body_chars"
                f" FROM chunks WHERE id IN ({placeholders})",
                tuple(chunk_id for chunk_id, _ in selected),
            ).fetchall()
        }
        results: list[dict] = []
        for rank, (chunk_id, similarity) in enumerate(selected):
            row = meta.get(chunk_id)
            if row is None:
                continue
            results.append(
                {
                    "note": row["path"],
                    "heading": row["heading"],
                    "title": row["title"],
                    "content": row["content"],
                    "token_count": int(row["token_count"]),
                    "body_chars": int(row["body_chars"]),
                    "semantic": similarity,
                    "semantic_rank": rank,
                }
            )
        return results

    def _apply_semantic_gates(
        self,
        semantic: list[dict],
        *,
        query_is_cjk: bool,
        note_tokens: dict[str, int] | None = None,
    ) -> tuple[list[dict], list[str]]:
        """Two gates on semantic-only candidates, each with a measured reason.

        * **Similarity floor, per language pair.** The single 0.55 floor was
          calibrated on same-language pairs. A zh-tuned embedding model
          (bge-small-zh-v1.5) systematically loses cosine across the zh/en
          boundary: on the demo vault, every zero-overlap miss was a
          cross-language pair, and one zh→en query's correct note sat at raw
          semantic rank-1 with cos 0.532 — admitted by no channel, dropped by
          a floor calibrated for a pair it is not. When the query and the
          candidate sit on opposite sides of the CJK/Latin boundary, the
          lower ``semantic_floor_cross`` applies instead. The measured
          separation on the demo corpus: cross-language true positives at
          0.4308–0.5323 vs same-query noise at ≤ 0.4099, so 0.42 splits them.
          The note's *title* decides its side of the boundary, not the matched
          chunk's text: a bilingual list note (鸟种清单's 常见种 section is
          Latin binomials, cjk_ratio 0.16) is still a Chinese note, and a
          chunk-level verdict would have floored the English query against it
          as a same-language pair at the full 0.55.
          The floor was measured against a *deeper* en→zh band too (true hits
          at cos 0.3697–0.3985) and deliberately not extended down to meet
          it: that band holds three-plus wrong same-corpus notes ahead of
          every true hit, and both tested extensions (a direction-specific
          0.36 floor, and a weighted semantic vote for lexically-mute
          cross-language notes) admitted or promoted more noise than signal
          — six rank-1 regressions, zero new hits, on the 43-case gate.
        * **Minimum substance, at note granularity.** The gate exists to keep
          near-empty persona placeholders (whose vectors hug the corpus
          centroid) from out-ranking real notes on cosine alone. A note whose
          sections are individually short — 设备清单: three chunks of 16–18
          tokens — is substantive as a whole and was structurally blind: no
          chunk could ever clear a per-chunk bar. The candidate passes when
          its own chunk clears the bar **or** the note's chunks combined do;
          a placeholder that is near-empty everywhere fails both.
        """
        gates: list[str] = []
        kept: list[dict] = []
        dropped_by_floor: dict[float, int] = {}
        dropped_tokens = 0
        for entry in semantic:
            # The note's title is its language identity; the matched chunk is
            # one section of it and may be in the other script entirely (a
            # species list, a code block). Notes without an H1 fall back to
            # the section heading, then to the chunk's own text — each step
            # is the best language proxy the row still carries.
            identity = (
                entry.get("title") or entry.get("heading") or entry["content"]
            )
            entry_is_cjk = cjk_ratio(identity) >= 0.5
            floor = (
                self.semantic_floor_cross
                if query_is_cjk != entry_is_cjk
                else self.semantic_floor
            )
            if entry["semantic"] < floor:
                dropped_by_floor[floor] = dropped_by_floor.get(floor, 0) + 1
                continue
            note_total = (note_tokens or {}).get(entry["note"], entry["token_count"])
            if (
                entry["token_count"] < self.semantic_min_tokens
                and note_total < self.semantic_min_tokens
            ):
                dropped_tokens += 1
                continue
            kept.append(entry)
        # One line per floor value actually applied, so a diagnostic reader
        # can tell a same-language drop from a cross-language one.
        for floor in sorted(dropped_by_floor):
            gates.append(f"semantic_floor>{floor}:dropped={dropped_by_floor[floor]}")
        if dropped_tokens:
            gates.append(f"min_tokens>={self.semantic_min_tokens}:dropped={dropped_tokens}")
        return kept, gates

    # ---------- fusion ----------

    def _fuse(
        self,
        lexical: list[dict],
        semantic: list[dict],
        allowed,
        query: Query,
        note_bodies: dict[str, int],
    ) -> list[Hit]:
        merged: dict[str, dict] = {}

        def slot(note: str) -> dict:
            entry = merged.get(note)
            if entry is None:
                entry = {
                    "note": note,
                    "heading": None,
                    "content": "",
                    "content_hash": None,
                    "updated_at": None,
                    "lexical": 0.0,
                    "semantic": 0.0,
                    "lexical_rank": None,
                    "semantic_rank": None,
                    "matched": set(),
                    "token_count": 0,
                    "body_chars": 0,
                    "phrase_level": 3,
                }
                merged[note] = entry
            return entry

        for entry in lexical[: self.rrf_depth]:
            target = slot(entry["note"])
            target["lexical"] = entry["lexical"]
            target["lexical_rank"] = entry["lexical_rank"]
            target["matched"] = entry["matched"]
            target["heading"] = entry["heading"]
            target["content"] = entry["content"]
            target["content_hash"] = entry["content_hash"]
            target["updated_at"] = entry["updated_at"]
            target["token_count"] = entry["token_count"]
            target["body_chars"] = entry["body_chars"]
            target["phrase_level"] = entry["phrase_level"]

        for entry in semantic[: self.rrf_depth]:
            target = slot(entry["note"])
            target["semantic"] = entry["semantic"]
            target["semantic_rank"] = entry["semantic_rank"]
            if not target["content"]:
                target["heading"] = entry["heading"]
                target["content"] = entry["content"]
            target["token_count"] = max(target["token_count"], entry["token_count"])
            target["body_chars"] = max(target["body_chars"], entry["body_chars"])

        hits: list[Hit] = []
        for note, entry in merged.items():
            if not read_allowed(note) or not allowed(note):
                continue
            score = 0.0
            if entry["lexical_rank"] is not None:
                score += 1.0 / (self.rrf_k + entry["lexical_rank"] + 1)
            if entry["semantic_rank"] is not None:
                score += 1.0 / (self.rrf_k + entry["semantic_rank"] + 1)
            # The title match must survive RRF. Without this multiplier a
            # wrapper query («关于X的内容») is won by any note clearing the
            # semantic floor with a weak lexical hit — two votes beat the title
            # holder's one, even against a BM25 of 2506. PHRASE_BONUS was defined
            # in v0.2 but never applied; it is load-bearing here. A full
            # two-channel score is 1/61 + 1/62 ≈ 0.0323; a structural-phrase
            # hit must clear it from one channel: 0.0164 × (1 + 1.0) > 0.0323.
            if entry["phrase_level"] <= 1:
                score *= 1.0 + PHRASE_BONUS * 2
            note_body = note_bodies.get(note, entry["body_chars"])
            if note_body < self.stub_body_chars:
                score *= self.stub_penalty
            # Query-aware excerpt window: the fixed head cut hid the very term
            # that matched whenever it sat past char 900 of a long chunk, and a
            # term-less excerpt forced a follow-up note_read the hit itself
            # should have answered. Center the window on the first matched
            # term when it lands deep; early matches keep the head unchanged.
            excerpt_source = entry["content"]
            if len(excerpt_source) > 900 and entry["matched"]:
                lowered = excerpt_source.lower()
                position = -1
                for term in sorted(entry["matched"]):
                    found_at = lowered.find(term)
                    if found_at >= 0:
                        position = found_at
                        break
                if position > 600:
                    excerpt_source = excerpt_source[max(0, position - 300) : position + 600]
            hits.append(
                Hit(
                    note=note,
                    heading=entry["heading"] or None,
                    excerpt=excerpt_source[:900],
                    content_hash=entry["content_hash"],
                    updated_at=entry["updated_at"],
                    score=score,
                    lexical_score=entry["lexical"],
                    semantic_score=entry["semantic"],
                    lexical_rank=entry["lexical_rank"],
                    semantic_rank=entry["semantic_rank"],
                    matched_terms=sorted(entry["matched"]),
                )
            )
        # Tie-break by evidence quality, then path. Two RRF votes from one
        # channel each land on the same 1/(k+1), and the old path-order tie
        # broke toward whichever note sorts first — often 00_Inbox. A note the
        # query *literally names* (lexical evidence) outranks one that merely
        # sits nearby in vector space when the fused scores tie.
        hits.sort(key=lambda hit: (-hit.score, not hit.matched_terms, hit.note))
        return hits[: max(1, min(query.limit, 50))]

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        from .text import tokenize

        return tokenize(text)

    def _meta_rows(self, connection: sqlite3.Connection, generation: int) -> list[tuple]:
        """One per-index-state snapshot of the active documents' parsed
        metadata — the row source for structured and backlink filters.

        Keyed like ``_stats_cache``: ``(PRAGMA schema_version, generation)``.
        A force rebuild bumps schema_version via DDL while restarting the
        generation counter, an incremental rebuild bumps generation, and a
        read bumps neither — so a long-lived Searcher can never serve the
        previous index's metadata. Private rows are refused at load time
        (graph.load_active_meta_rows), once, not per query."""
        from .graph import load_active_meta_rows

        key = (
            connection.execute("PRAGMA schema_version").fetchone()[0],
            generation,
        )
        cache = getattr(self, "_meta_rows_cache", None)
        if cache is not None and cache.get("key") == key:
            return cache["rows"]
        rows = load_active_meta_rows(connection)
        self._meta_rows_cache = {
            "key": key,
            "rows": rows,
            # Path-keyed parsed view for the include_content enrichment: the
            # registry hands this to _enrich_search_hits when THIS query had
            # filters (the load above then ran on that query's own
            # connection, so the map is current by construction), and
            # enrichment reads parsed rows from memory instead of opening a
            # second SQLite connection and re-parsing the JSON columns.
            "by_path": {
                row[0]: {"frontmatter": row[6], "tags": row[4], "outlinks": row[5]}
                for row in rows
            },
        }
        return rows

    def cached_meta_by_path(self) -> dict[str, dict] | None:
        """The path-keyed parsed metadata map of the index state this Searcher
        last loaded meta rows for, or None when it never did. The registry
        passes it to the include_content enrichment only alongside a filtered
        query — the load that filled this map ran on that query's own
        connection, so the map is current by construction; a filterless query
        must keep the bounded SQL fallback, because a map left over from an
        earlier generation would serve one-write-stale metadata."""
        cache = getattr(self, "_meta_rows_cache", None)
        if cache is None:
            return None
        return cache.get("by_path")


# ---------- schema-stamp read guard ----------
#
# initialize() opens every read, and its DROP-and-recreate branch is the one
# path where a read destroys data: a database stamped at a foreign schema
# version was wiped in place by the very query that touched it (reproduced as
# REPRO7 — documents 5 -> 0 behind a query, then every further search empty
# until a rebuild). The registry preflights this rule before every tool call,
# but the Searcher is also driven directly (the eval harness, the healthcheck,
# library callers), so the class carries its own guard: refuse, never wipe.
# The rule and the typing mirror tools.registry._schema_stamp_conflict_detail
# — a genuine stamp mismatch is diagnosed as one, while a meta table that
# exists but cannot be inspected refuses with the exception named (a transient
# lock must not be mislabelled a schema conflict, round-8 M5) — and the texts
# stay in the registry refusal's vocabulary so the two surfaces read alike.


def _schema_stamp_guard(db_path: Path) -> None:
    """Refuse — with a structured GatewayError — when opening ``db_path``
    through initialize() would take its DROP-and-recreate branch; return when
    the read may proceed.

    Deliberately narrower than refusing every non-current database: a missing
    file or a missing stamp only ever CREATEs missing tables, and refusing
    those reads would break the first search on a fresh vault. The DROP branch
    runs exactly when a stamp exists and differs from the running code — and
    when the meta table exists but cannot be inspected, where initialize()
    crashes mid-read either way, so the guarded refusal beats the raw error.
    Detection reads raw through connect() only: a checker that destroys what
    it checks is how a read wiped a serving index.
    """
    if not db_path.exists():
        return
    try:
        connection = connect(db_path)
    except Exception:  # noqa: BLE001 - unreadable here means unreadable there; let the read fail as it always has
        return
    try:
        tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        if "meta" not in tables:
            return  # no stamp -> initialize() only creates, nothing to drop
        stamped = get_meta(connection, "schema_version")
        if stamped is None:
            return
        if int(stamped) != SCHEMA_VERSION:
            raise GatewayError(
                code="INDEX_UNAVAILABLE",
                message=(
                    "index schema stamp does not match this gateway; search"
                    " refused to open the database through initialize(),"
                    " which would DROP the mismatched index"
                ),
                recovery=(
                    "Call index_rebuild so the schema stamp matches this"
                    " gateway, then search again"
                ),
                details={
                    "db_path": str(db_path),
                    "stamped_schema_version": int(stamped),
                    "expected_schema_version": SCHEMA_VERSION,
                },
            )
        return
    except GatewayError:
        # The mismatch refusal above must reach the caller as itself, not be
        # rewrapped by the inspection-failure arm below.
        raise
    except Exception as error:
        # meta exists but cannot be queried (foreign shape, a transient
        # lock): initialize() crashes on it mid-read either way, so a guarded
        # refusal beats the raw error the read would have raised. The refusal
        # is raised, not swallowed — and typed like the registry's: the
        # exception class and message ride in the text, so a lock is not
        # diagnosed as a schema mismatch.
        raise GatewayError(
            code="INDEX_UNAVAILABLE",
            message=(
                "index meta could not be inspected"
                f" ({type(error).__name__}: {error}); search refused to open"
                " the database through initialize() as a precaution — the"
                " index was left untouched"
            ),
            recovery=(
                "Resolve the inspection failure, or call index_rebuild once"
                " the lock is free"
            ),
            details={
                "db_path": str(db_path),
                "error": f"{type(error).__name__}: {error}",
            },
        ) from error
    finally:
        connection.close()


_SEARCH_CORE_TABLES = frozenset(
    {"meta", "documents", "chunks", "postings", "embeddings", "model_meta"}
)


def _scope_reason_for(query: Query, has_filters: bool) -> str:
    if not has_filters:
        return "empty_query"
    if query.prefixes:
        return "explicit_prefixes"
    return "include_archive" if query.include_archive else "default"


def _prepare_scope_and_filter_only(
    connection: sqlite3.Connection,
    searcher,
    generation: int,
    query: Query,
    tokens: list[str],
) -> tuple[callable, list[Hit]]:
    from .graph import filter_metadata_rows, filter_only_entries

    raw_scope = searcher._scope(query)
    requested_status = str((query.filters or {}).get("status") or "").strip().lower()
    superseded_map = searcher._superseded_map(connection, generation)
    filter_superseded = (
        not query.include_superseded
        and requested_status not in ("superseded", "expired")
        and bool(superseded_map)
    )

    def base_scope(note: str) -> bool:
        if filter_superseded and note in superseded_map:
            return False
        return raw_scope(note)

    if not query.filters:
        return base_scope, []
    matched = filter_metadata_rows(
        searcher._meta_rows(connection, generation), **query.filters
    )
    if matched is None:
        return base_scope, []

    def filtered_scope(note: str) -> bool:
        return note in matched and base_scope(note)

    if tokens:
        return filtered_scope, []
    entries = filter_only_entries(connection, matched, base_scope, query.limit)
    hits = [
        Hit(
            note=entry["note"],
            heading=entry["heading"],
            excerpt=entry["excerpt"],
            content_hash=entry["content_hash"],
            updated_at=entry["updated_at"],
            score=1.0,
            lexical_score=0.0,
            semantic_score=0.0,
            lexical_rank=idx,
            semantic_rank=None,
            matched_terms=[],
        )
        for idx, entry in enumerate(entries)
    ]
    return filtered_scope, hits


def _open_guarded_connection(db_path: Path) -> sqlite3.Connection:
    """Open one connection for Searcher.search(), enforcing the schema-stamp
    read guard on the same handle so a healthy query opens SQLite once."""
    if not db_path.exists():
        return initialize(db_path)
    connection = connect(db_path)
    try:
        tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        if "meta" not in tables:
            connection.close()
            return initialize(db_path)
        stamped = get_meta(connection, "schema_version")
        if stamped is None:
            connection.close()
            return initialize(db_path)
        if int(stamped) != SCHEMA_VERSION:
            raise GatewayError(
                code="INDEX_UNAVAILABLE",
                message=(
                    "index schema stamp does not match this gateway; search"
                    " refused to open the database through initialize(),"
                    " which would DROP the mismatched index"
                ),
                recovery=(
                    "Call index_rebuild so the schema stamp matches this"
                    " gateway, then search again"
                ),
                details={
                    "db_path": str(db_path),
                    "stamped_schema_version": int(stamped),
                    "expected_schema_version": SCHEMA_VERSION,
                },
            )
        if not _SEARCH_CORE_TABLES.issubset(tables):
            connection.close()
            return initialize(db_path)
        return connection
    except GatewayError:
        connection.close()
        raise
    except Exception as error:
        connection.close()
        raise GatewayError(
            code="INDEX_UNAVAILABLE",
            message=(
                "index meta could not be inspected"
                f" ({type(error).__name__}: {error}); search refused to open"
                " the database through initialize() as a precaution — the"
                " index was left untouched"
            ),
            recovery=(
                "Resolve the inspection failure, or call index_rebuild once"
                " the lock is free"
            ),
            details={
                "db_path": str(db_path),
                "error": f"{type(error).__name__}: {error}",
            },
        ) from error

