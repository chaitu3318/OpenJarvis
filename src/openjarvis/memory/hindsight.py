"""Hindsight: hybrid scored long-term memory (fork addition, see FORK_CHANGES.md).

Ported from SageAI's ``core/memory_engine.py``. Where the stock ``local``
fact store keeps a flat list of strings, Hindsight keeps typed memories in
SQLite and ranks them on recall:

* Kinds: ``FACT`` (durable statements), ``EPISODE`` (one chat exchange),
  ``SKILL`` (how something was done), ``SUMMARY`` (a single rolling summary)
  and ``DIRECTIVE`` (standing rules distilled by Nightshift).
* Each memory has an importance (0 to 1), a pin flag, an access count and an
  embedding.
* Recall score = 0.55 semantic + 0.25 lexical (FTS5 BM25) + 0.15 importance
  + 0.05 recency, plus 0.15 if pinned. A memory needs some semantic or
  lexical match to be returned at all.
* A new FACT whose embedding is at least 0.88 cosine-similar to an existing
  FACT is merged into it instead of stored twice.
* :meth:`HindsightStore.decay_and_prune` lowers the importance of unpinned,
  never-recalled episodes by 15% per idle week and deletes those below 0.15.

Hindsight is a drop-in :class:`FactStore`, so the memory service, the
injection scanner's trust tiers and ``promote_reviewed`` keep working. Turn it
on with ``[memory] backend = "hindsight"``.

Embeddings come from ``OPENJARVIS_HINDSIGHT_EMBEDDER``:

* ``hash`` (default): a dependency-free hashed bag of words and bigrams.
  Good for near-duplicate detection and keyword-ish recall, no model needed.
* ``ollama:<model>`` such as ``ollama:nomic-embed-text``, via
  :class:`~openjarvis.tools.storage.embeddings.OllamaEmbedder`.
* ``st:<model>`` such as ``st:all-MiniLM-L6-v2``, via sentence-transformers.

If the configured embedder fails, Hindsight falls back to ``hash`` and logs it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Sequence

from openjarvis.core.paths import get_config_dir
from openjarvis.core.registry import FactStoreRegistry
from openjarvis.memory.store import (
    RECALLABLE_TRUST_TIERS,
    TRUST_AUTO,
    TRUST_TRUSTED,
    TRUST_UNTRUSTED,
    Fact,
    FactStore,
)

logger = logging.getLogger(__name__)

KIND_FACT = "FACT"
KIND_EPISODE = "EPISODE"
KIND_SKILL = "SKILL"
KIND_SUMMARY = "SUMMARY"
KIND_DIRECTIVE = "DIRECTIVE"
KINDS = (KIND_FACT, KIND_EPISODE, KIND_SKILL, KIND_SUMMARY, KIND_DIRECTIVE)

# Kinds that FactStore.list() exposes (and so reach every system prompt via
# load_configured_facts). Episodes stay out: they are many and raw.
_LISTED_KINDS = (KIND_FACT, KIND_SKILL, KIND_SUMMARY, KIND_DIRECTIVE)

W_SEMANTIC = 0.55
W_LEXICAL = 0.25
W_IMPORTANCE = 0.15
W_RECENCY = 0.05
PIN_BONUS = 0.15
MERGE_SIMILARITY = 0.88
MIN_SEMANTIC = 0.25
DECAY_FACTOR = 0.85
DECAY_IDLE_DAYS = 7.0
PRUNE_BELOW = 0.15
RECENCY_HALF_LIFE_DAYS = 14.0

_EMBEDDER_ENV = "OPENJARVIS_HINDSIGHT_EMBEDDER"
_HASH_DIM = 512


@dataclass(slots=True)
class Memory:
    """One Hindsight memory row."""

    id: int
    kind: str
    text: str
    source: str = ""
    trust: str = ""
    importance: float = 0.5
    pinned: bool = False
    access_count: int = 0
    consolidated: bool = False
    created_at: float = 0.0
    last_access: float = 0.0
    score: float = 0.0

    @property
    def trusted_for_recall(self) -> bool:
        return (self.trust or "").strip().lower() in RECALLABLE_TRUST_TIERS

    def to_fact(self) -> Fact:
        return Fact(
            text=self.text,
            source=self.source,
            created_at=self.created_at,
            trust=self.trust,
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "text": self.text,
            "source": self.source,
            "trust": self.trust,
            "importance": round(self.importance, 3),
            "pinned": self.pinned,
            "access_count": self.access_count,
            "consolidated": self.consolidated,
            "created_at": self.created_at,
            "last_access": self.last_access,
            "score": round(self.score, 3),
        }


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

EmbedFn = Callable[[List[str]], List[List[float]]]

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokens(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if len(t) >= 2]


def hash_embed(texts: List[str], dim: int = _HASH_DIM) -> List[List[float]]:
    """Hashed bag of unigrams and bigrams, L2-normalised. No dependencies."""
    out: List[List[float]] = []
    for text in texts:
        vec = [0.0] * dim
        toks = _tokens(text)
        grams = toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]
        for g in grams:
            h = int.from_bytes(
                hashlib.blake2b(g.encode(), digest_size=8).digest(), "big"
            )
            vec[h % dim] += -1.0 if (h >> 63) & 1 else 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        out.append([v / norm for v in vec] if norm else vec)
    return out


def _wrap_embedder(embedder: Any) -> EmbedFn:
    def fn(texts: List[str]) -> List[List[float]]:
        arr = embedder.embed(texts)
        return [list(map(float, row)) for row in arr]

    return fn


def resolve_embedder(spec: Optional[str] = None) -> EmbedFn:
    """Build an embedding function from ``hash``, ``ollama:<m>`` or ``st:<m>``."""
    spec = (spec if spec is not None else os.environ.get(_EMBEDDER_ENV, "")).strip()
    if not spec or spec == "hash":
        return hash_embed
    kind, _, model = spec.partition(":")
    try:
        if kind == "ollama":
            from openjarvis.tools.storage.embeddings import OllamaEmbedder

            return _wrap_embedder(OllamaEmbedder(model or "nomic-embed-text"))
        if kind in ("st", "sentence-transformers"):
            from openjarvis.tools.storage.embeddings import (
                SentenceTransformerEmbedder,
            )

            return _wrap_embedder(
                SentenceTransformerEmbedder(model or "all-MiniLM-L6-v2")
            )
    except Exception as exc:  # optional deps missing, etc.
        logger.warning("Hindsight embedder %r unavailable (%s); using hash", spec, exc)
        return hash_embed
    logger.warning("Unknown Hindsight embedder %r; using hash", spec)
    return hash_embed


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _fts_query(query: str) -> str:
    seen: List[str] = []
    for tok in _tokens(query):
        if tok not in seen:
            seen.append(tok)
    return " OR ".join(f'"{t}"' for t in seen[:12])


def _recency(ts: float, now: float) -> float:
    if not ts:
        return 0.5
    age_days = max(0.0, (now - ts) / 86400.0)
    return math.exp(-age_days / RECENCY_HALF_LIFE_DAYS)


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------

_COLUMNS = (
    "id, kind, text, source, trust, importance, pinned, access_count, "
    "consolidated, created_at, last_access"
)


def _row_to_memory(row: Sequence[Any]) -> Memory:
    return Memory(
        id=int(row[0]),
        kind=row[1],
        text=row[2],
        source=row[3] or "",
        trust=row[4] or "",
        importance=float(row[5]),
        pinned=bool(row[6]),
        access_count=int(row[7]),
        consolidated=bool(row[8]),
        created_at=float(row[9] or 0),
        last_access=float(row[10] or 0),
    )


def _default_db_path(path: str | Path | None) -> Path:
    if path is None or str(path) == "":
        return get_config_dir() / "hindsight.db"
    p = Path(path).expanduser()
    # The stock config points facts_path at a .jsonl; keep a sibling DB.
    if p.suffix.lower() in (".jsonl", ".json"):
        return p.with_name("hindsight.db")
    return p


@FactStoreRegistry.register("hindsight")
class HindsightStore(FactStore):
    """SQLite-backed hybrid memory implementing the :class:`FactStore` API."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        max_facts: int = 1000,
        embedder: Optional[EmbedFn] = None,
        now: Optional[Callable[[], float]] = None,
    ) -> None:
        if max_facts <= 0:
            raise ValueError("max_facts must be positive")
        self._path = _default_db_path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._max_facts = max_facts
        self._embed = embedder or resolve_embedder()
        self._now = now or time.time
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._create_tables()

    # -- schema ---------------------------------------------------------------

    def _create_tables(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    text TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT '',
                    trust TEXT NOT NULL DEFAULT '',
                    importance REAL NOT NULL DEFAULT 0.5,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    consolidated INTEGER NOT NULL DEFAULT 0,
                    embedding TEXT,
                    created_at REAL NOT NULL,
                    last_access REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memories_kind ON memories(kind);
                """
            )
            try:
                self._conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts "
                    "USING fts5(text, content='memories', content_rowid='id')"
                )
                self._fts = True
            except sqlite3.OperationalError:
                self._fts = False
            self._conn.commit()

    def _fts_insert(self, mem_id: int, text: str) -> None:
        if self._fts:
            self._conn.execute(
                "INSERT INTO memories_fts(rowid, text) VALUES (?, ?)", (mem_id, text)
            )

    def _fts_delete(self, mem_id: int, text: str) -> None:
        if self._fts:
            self._conn.execute(
                "INSERT INTO memories_fts(memories_fts, rowid, text) "
                "VALUES ('delete', ?, ?)",
                (mem_id, text),
            )

    def _embed_one(self, text: str) -> List[float]:
        try:
            return self._embed([text])[0]
        except Exception as exc:
            logger.warning("Hindsight embedding failed (%s); using hash", exc)
            self._embed = hash_embed
            return hash_embed([text])[0]

    # -- core write -----------------------------------------------------------

    def remember(
        self,
        text: str,
        *,
        kind: str = KIND_FACT,
        source: str = "",
        trust: str = TRUST_AUTO,
        importance: float = 0.5,
        pinned: bool = False,
    ) -> Optional[int]:
        """Store a memory and return its id, or the id it was merged into.

        Returns ``None`` when *text* is empty.
        """
        text = (text or "").strip()
        kind = (kind or KIND_FACT).upper()
        if not text:
            return None
        if kind not in KINDS:
            raise ValueError(f"Unknown memory kind: {kind!r}")
        trust = (trust or "").strip().lower()
        importance = min(1.0, max(0.0, float(importance)))
        vec = self._embed_one(text)
        now = self._now()
        with self._lock:
            if kind == KIND_SUMMARY:
                row = self._conn.execute(
                    "SELECT id, text FROM memories WHERE kind = ? "
                    "ORDER BY id DESC LIMIT 1",
                    (KIND_SUMMARY,),
                ).fetchone()
                if row is not None:
                    self._fts_delete(row[0], row[1])
                    self._conn.execute(
                        "UPDATE memories SET text = ?, embedding = ?, trust = ?, "
                        "importance = ?, last_access = ? WHERE id = ?",
                        (text, json.dumps(vec), trust, importance, now, row[0]),
                    )
                    self._fts_insert(row[0], text)
                    self._conn.commit()
                    return int(row[0])
            if kind in (KIND_FACT, KIND_DIRECTIVE):
                merged = self._merge_duplicate(kind, text, vec, trust, importance)
                if merged is not None:
                    self._conn.commit()
                    return merged
            cur = self._conn.execute(
                "INSERT INTO memories (kind, text, source, trust, importance, "
                "pinned, embedding, created_at, last_access) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    kind,
                    text,
                    source,
                    trust,
                    importance,
                    int(pinned),
                    json.dumps(vec),
                    now,
                    now,
                ),
            )
            mem_id = int(cur.lastrowid)
            self._fts_insert(mem_id, text)
            self._enforce_cap()
            self._conn.commit()
            return mem_id

    def _merge_duplicate(
        self, kind: str, text: str, vec: List[float], trust: str, importance: float
    ) -> Optional[int]:
        rows = self._conn.execute(
            "SELECT id, text, trust, importance, embedding FROM memories "
            "WHERE kind = ?",
            (kind,),
        ).fetchall()
        lowered = text.lower()
        best: Optional[tuple] = None
        for mem_id, old_text, old_trust, old_imp, emb in rows:
            if old_text.lower() == lowered:
                sim = 1.0
            else:
                sim = cosine(vec, json.loads(emb) if emb else [])
            if sim >= MERGE_SIMILARITY and (best is None or sim > best[0]):
                best = (sim, mem_id, old_text, old_trust, old_imp)
        if best is None:
            return None
        _, mem_id, old_text, old_trust, old_imp = best
        # A hostile re-derivation can quarantine a recallable copy; nothing
        # auto-promotes the other way (same rule as LocalFactStore).
        new_trust = old_trust
        if trust not in RECALLABLE_TRUST_TIERS:
            new_trust = trust or TRUST_UNTRUSTED
        # Keep the longer wording: it usually carries more detail.
        keep_text = text if len(text) > len(old_text) else old_text
        self._conn.execute(
            "UPDATE memories SET text = ?, trust = ?, importance = ?, "
            "last_access = ? WHERE id = ?",
            (
                keep_text,
                new_trust,
                min(1.0, max(old_imp, importance) + 0.05),
                self._now(),
                mem_id,
            ),
        )
        if keep_text != old_text:
            self._fts_delete(mem_id, old_text)
            self._fts_insert(mem_id, keep_text)
            self._conn.execute(
                "UPDATE memories SET embedding = ? WHERE id = ?",
                (json.dumps(vec), mem_id),
            )
        return int(mem_id)

    def _enforce_cap(self) -> None:
        """Keep at most max_facts listed memories, evicting the weakest."""
        (n,) = self._conn.execute(
            f"SELECT COUNT(*) FROM memories WHERE kind IN "
            f"({','.join('?' * len(_LISTED_KINDS))})",
            _LISTED_KINDS,
        ).fetchone()
        excess = n - self._max_facts
        if excess <= 0:
            return
        victims = self._conn.execute(
            f"SELECT id, text FROM memories WHERE pinned = 0 AND kind IN "
            f"({','.join('?' * len(_LISTED_KINDS))}) "
            "ORDER BY importance ASC, last_access ASC LIMIT ?",
            (*_LISTED_KINDS, excess),
        ).fetchall()
        for mem_id, text in victims:
            self._delete_locked(mem_id, text)

    def _delete_locked(self, mem_id: int, text: str) -> None:
        self._fts_delete(mem_id, text)
        self._conn.execute("DELETE FROM memories WHERE id = ?", (mem_id,))

    # -- recall ---------------------------------------------------------------

    def recall(
        self,
        query: str,
        k: int = 6,
        *,
        kinds: Optional[Iterable[str]] = None,
        include_untrusted: bool = False,
        touch: bool = True,
    ) -> List[Memory]:
        """Return the *k* best memories for *query* by hybrid score."""
        kind_list = [x.upper() for x in kinds] if kinds else list(KINDS)
        now = self._now()
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_COLUMNS}, embedding FROM memories WHERE kind IN "
                f"({','.join('?' * len(kind_list))}) "
                "ORDER BY last_access DESC LIMIT 2000",
                kind_list,
            ).fetchall()
            query = (query or "").strip()
            ranked: List[Memory] = []
            if not query:
                for row in rows:
                    mem = _row_to_memory(row)
                    mem.score = mem.importance + (PIN_BONUS if mem.pinned else 0.0)
                    ranked.append(mem)
            else:
                lexical = self._lexical_scores(query)
                q_vec = self._embed_one(query)
                q_words = _tokens(query)
                for row in rows:
                    mem = _row_to_memory(row)
                    emb = row[11]
                    sem = max(0.0, cosine(q_vec, json.loads(emb) if emb else []))
                    lex = lexical.get(mem.id, 0.0)
                    if lex == 0.0 and q_words:
                        hay = mem.text.lower()
                        hits = sum(1 for w in q_words if w in hay)
                        if hits:
                            lex = min(1.0, hits / len(q_words)) * 0.6
                    if sem < MIN_SEMANTIC and lex <= 0.0:
                        continue
                    mem.score = (
                        W_SEMANTIC * sem
                        + W_LEXICAL * lex
                        + W_IMPORTANCE * mem.importance
                        + W_RECENCY * _recency(mem.last_access or mem.created_at, now)
                        + (PIN_BONUS if mem.pinned else 0.0)
                    )
                    ranked.append(mem)
            if not include_untrusted:
                ranked = [m for m in ranked if m.trusted_for_recall]
            ranked.sort(key=lambda m: m.score, reverse=True)
            top = ranked[: max(0, k)]
            if touch and top:
                self._conn.executemany(
                    "UPDATE memories SET access_count = access_count + 1, "
                    "last_access = ? WHERE id = ?",
                    [(now, m.id) for m in top],
                )
                self._conn.commit()
        if query:
            _publish_recall(query, top)
        return top

    def _lexical_scores(self, query: str) -> dict:
        if not self._fts:
            return {}
        q = _fts_query(query)
        if not q:
            return {}
        try:
            rows = self._conn.execute(
                "SELECT rowid, bm25(memories_fts) FROM memories_fts "
                "WHERE memories_fts MATCH ? LIMIT 200",
                (q,),
            ).fetchall()
        except sqlite3.OperationalError:
            return {}
        out = {}
        for rowid, rank in rows:
            r = abs(float(rank or 0.0))
            out[int(rowid)] = r / (2.0 + r)
        return out

    # -- episodes, summary, maintenance --------------------------------------

    def record_episode(
        self, user_text: str, assistant_text: str = "", *, trust: str = TRUST_AUTO
    ) -> Optional[int]:
        """Store one chat exchange as an EPISODE (used by Nightshift)."""
        user_text = (user_text or "").strip()
        if not user_text:
            return None
        text = f"User: {user_text}"
        if assistant_text and assistant_text.strip():
            text += f"\nAssistant: {assistant_text.strip()}"
        return self.remember(
            text[:4000], kind=KIND_EPISODE, source="chat", trust=trust, importance=0.4
        )

    def set_summary(self, text: str, *, trust: str = TRUST_AUTO) -> Optional[int]:
        return self.remember(
            text, kind=KIND_SUMMARY, source="summary", trust=trust, importance=0.75
        )

    def unconsolidated_episodes(self, limit: int = 50) -> List[Memory]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_COLUMNS} FROM memories WHERE kind = ? "
                "AND consolidated = 0 ORDER BY id ASC LIMIT ?",
                (KIND_EPISODE, limit),
            ).fetchall()
        return [_row_to_memory(r) for r in rows]

    def mark_consolidated(self, ids: Iterable[int]) -> int:
        ids = list(ids)
        if not ids:
            return 0
        with self._lock:
            cur = self._conn.executemany(
                "UPDATE memories SET consolidated = 1 WHERE id = ?",
                [(i,) for i in ids],
            )
            self._conn.commit()
            return cur.rowcount

    def pin(self, mem_id: int, pinned: bool = True) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE memories SET pinned = ? WHERE id = ?", (int(pinned), mem_id)
            )
            self._conn.commit()
            return cur.rowcount > 0

    def forget(self, mem_id: int) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT text FROM memories WHERE id = ?", (mem_id,)
            ).fetchone()
            if row is None:
                return False
            self._delete_locked(mem_id, row[0])
            self._conn.commit()
            return True

    def decay_and_prune(self) -> dict:
        """Decay idle, never-recalled episodes and prune the faded ones.

        Importance is multiplied by 0.85 for each full idle week since the
        memory was last touched, then anything unpinned below 0.15 is deleted.
        FACT, SKILL, SUMMARY and DIRECTIVE memories never decay.
        """
        now = self._now()
        decayed = 0
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, importance, last_access FROM memories WHERE kind = ? "
                "AND pinned = 0 AND access_count = 0",
                (KIND_EPISODE,),
            ).fetchall()
            for mem_id, imp, last in rows:
                weeks = int(max(0.0, now - float(last)) / 86400.0 // DECAY_IDLE_DAYS)
                if weeks <= 0:
                    continue
                self._conn.execute(
                    "UPDATE memories SET importance = ?, last_access = ? WHERE id = ?",
                    (
                        float(imp) * (DECAY_FACTOR**weeks),
                        float(last) + weeks * DECAY_IDLE_DAYS * 86400.0,
                        mem_id,
                    ),
                )
                decayed += 1
            victims = self._conn.execute(
                "SELECT id, text FROM memories WHERE kind = ? AND pinned = 0 "
                "AND importance < ?",
                (KIND_EPISODE, PRUNE_BELOW),
            ).fetchall()
            for mem_id, text in victims:
                self._delete_locked(mem_id, text)
            self._conn.commit()
        return {"decayed": decayed, "pruned": len(victims)}

    def stats(self) -> dict:
        with self._lock:
            rows = self._conn.execute(
                "SELECT kind, COUNT(*) FROM memories GROUP BY kind"
            ).fetchall()
        counts = {k: 0 for k in KINDS}
        counts.update({k: n for k, n in rows})
        return {"path": str(self._path), "fts5": self._fts, "counts": counts}

    def memories(self, kinds: Optional[Iterable[str]] = None) -> List[Memory]:
        kind_list = [x.upper() for x in kinds] if kinds else list(KINDS)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_COLUMNS} FROM memories WHERE kind IN "
                f"({','.join('?' * len(kind_list))}) ORDER BY id ASC",
                kind_list,
            ).fetchall()
        return [_row_to_memory(r) for r in rows]

    # -- FactStore API --------------------------------------------------------

    def add(self, text: str, source: str = "", trust: str = "") -> bool:
        text = (text or "").strip()
        if not text:
            return False
        with self._lock:
            before = self._count_listed()
            self.remember(text, kind=KIND_FACT, source=source, trust=trust)
            return self._count_listed() > before

    def add_with_trust(self, text: str, source: str = "", trust: str = "") -> bool:
        return self.add(text, source=source, trust=trust)

    def _listed(self) -> List[Memory]:
        return self.memories(_LISTED_KINDS)

    def _count_listed(self) -> int:
        (n,) = self._conn.execute(
            f"SELECT COUNT(*) FROM memories WHERE kind IN "
            f"({','.join('?' * len(_LISTED_KINDS))})",
            _LISTED_KINDS,
        ).fetchone()
        return int(n)

    def set_trust(self, index: int, trust: str) -> bool:
        trust = (trust or "").strip().lower()
        if trust not in {TRUST_AUTO, TRUST_TRUSTED, TRUST_UNTRUSTED}:
            raise ValueError(f"Unknown fact trust tier: {trust!r}")
        with self._lock:
            listed = self._listed()
            if not 0 <= index < len(listed):
                return False
            self._conn.execute(
                "UPDATE memories SET trust = ? WHERE id = ?", (trust, listed[index].id)
            )
            self._conn.commit()
            return True

    def promote_reviewed(self, index: int, expected_text: str) -> bool:
        with self._lock:
            listed = self._listed()
            if not 0 <= index < len(listed):
                return False
            mem = listed[index]
            if mem.text != expected_text or mem.trusted_for_recall:
                return False
            self._conn.execute(
                "UPDATE memories SET trust = ? WHERE id = ?", (TRUST_TRUSTED, mem.id)
            )
            self._conn.commit()
            return True

    def list(self) -> List[Fact]:
        return [m.to_fact() for m in self._listed()]

    def clear(self) -> int:
        with self._lock:
            (n,) = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()
            self._conn.execute("DELETE FROM memories")
            if self._fts:
                self._conn.execute(
                    "INSERT INTO memories_fts(memories_fts) VALUES ('delete-all')"
                )
            self._conn.commit()
            return int(n)

    def count(self) -> int:
        with self._lock:
            return self._count_listed()

    @property
    def path(self) -> Path:
        return self._path

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _publish_recall(query: str, hits: List[Memory]) -> None:
    try:
        from openjarvis.mind.events import publish

        publish(
            None,
            "recall",
            {
                "query": query[:200],
                "hits": [
                    {
                        "id": m.id,
                        "kind": m.kind,
                        "text": m.text[:160],
                        "score": round(m.score, 3),
                    }
                    for m in hits
                ],
            },
        )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Helpers for tools and operators
# ---------------------------------------------------------------------------

_configured: Optional[HindsightStore] = None
_configured_lock = threading.Lock()


def get_configured_store(config: Any = None) -> Optional[HindsightStore]:
    """Return the Hindsight store if ``[memory] backend = "hindsight"``."""
    global _configured
    if config is None:
        try:
            from openjarvis.core.config import load_config

            config = load_config()
        except Exception:
            return None
    mem = getattr(config, "memory", None)
    if mem is None or str(getattr(mem, "backend", "")).lower() != "hindsight":
        return None
    with _configured_lock:
        if _configured is None:
            _configured = HindsightStore(
                getattr(mem, "facts_path", None),
                max_facts=getattr(mem, "max_facts", 1000),
            )
        return _configured


def format_recall(memories: List[Memory]) -> str:
    if not memories:
        return "No matching memories."
    lines = [
        f"- [{m.kind.lower()}{', pinned' if m.pinned else ''}] {m.text}"
        f" (score {m.score:.2f})"
        for m in memories
    ]
    return "\n".join(lines)


def recall_for_tool(query: str, k: int = 6) -> Optional[str]:
    """Text answer for ``memory_manage(action="recall")``; None if not enabled."""
    store = get_configured_store()
    if store is None:
        return None
    return format_recall(store.recall(query, k))


def recall_tool_result(tool_name: str, query: str) -> Any:
    """``ToolResult`` for ``memory_manage(action="recall", entry=<query>)``."""
    from openjarvis.core.types import ToolResult

    text = recall_for_tool(query)
    if text is None:
        return ToolResult(
            tool_name=tool_name,
            success=False,
            content='Recall needs [memory] backend = "hindsight" in config.toml.',
        )
    return ToolResult(tool_name=tool_name, success=True, content=text)


def ensure_registered() -> None:
    if not FactStoreRegistry.contains("hindsight"):
        FactStoreRegistry.register_value("hindsight", HindsightStore)


__all__ = [
    "KINDS",
    "KIND_DIRECTIVE",
    "KIND_EPISODE",
    "KIND_FACT",
    "KIND_SKILL",
    "KIND_SUMMARY",
    "HindsightStore",
    "Memory",
    "cosine",
    "ensure_registered",
    "format_recall",
    "get_configured_store",
    "hash_embed",
    "recall_for_tool",
    "recall_tool_result",
    "resolve_embedder",
]
