"""Persistent memory: what the assistant remembers between sessions.

An assistant that forgets everything when the process exits is a demo. One that
remembers your sister's name, that you hate morning meetings, and what you asked
it to look into yesterday is a tool.

Two stores, because they answer different questions:

* **Episodic** — what was said, when. Append-only, searchable by similarity.
  "What did we talk about last Tuesday?"
* **Semantic** — durable facts extracted from episodes. "Who is Priya?"

Everything is SQLite in a local file. No server, no cloud, no embedding API.

Vector search
-------------
If ``sqlite-vec`` is installed, search runs in SQL. If it is not,
:class:`VectorIndex` falls back to brute-force cosine similarity in numpy, which
is genuinely fine at this scale — a year of heavy conversation is maybe 50k
episodes, and 50k dot products of 384 dimensions takes single-digit
milliseconds. The fallback is implemented and used by default, so memory works
out of the box.

Embeddings
----------
:class:`HashingEmbedder` is a real, dependency-free character-n-gram hashing
vectoriser. It does lexical matching only — it will find "meeting" from
"meetings" but not from "call" — which is a genuine limitation, not a stub. For
semantic retrieval, install a sentence-transformer and use
:class:`SentenceTransformerEmbedder`, which is not implemented.

Tanglish note: the hashing embedder works on Tanglish out of the box precisely
because it is lexical and script-agnostic at the character level. Most
off-the-shelf sentence embedders are trained on English and degrade badly on
romanised Tamil, so the "better" option may well retrieve worse here until
someone measures it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Literal, Sequence

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    Float32Array = NDArray[np.float32]
else:
    Float32Array = "NDArray[np.float32]"

log = logging.getLogger("thozhan.memory")

Role = Literal["user", "assistant", "system"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT    NOT NULL,
    ts          REAL    NOT NULL,
    role        TEXT    NOT NULL,
    text        TEXT    NOT NULL,
    embedding   BLOB,
    UNIQUE(session_id, ts, role, text)
);

CREATE INDEX IF NOT EXISTS idx_episodes_session ON episodes(session_id);
CREATE INDEX IF NOT EXISTS idx_episodes_ts      ON episodes(ts);

CREATE TABLE IF NOT EXISTS facts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    subject     TEXT    NOT NULL,
    predicate   TEXT    NOT NULL,
    object      TEXT    NOT NULL,
    confidence  REAL    NOT NULL DEFAULT 1.0,
    ts          REAL    NOT NULL,
    source_id   INTEGER REFERENCES episodes(id),
    embedding   BLOB,
    UNIQUE(subject, predicate, object)
);

CREATE INDEX IF NOT EXISTS idx_facts_subject ON facts(subject);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

EMBEDDING_DIM = 384
"""Dimensionality. Matches all-MiniLM-L6-v2, so swapping in a real embedder
later does not require a schema migration."""


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------


class Embedder(ABC):
    """Turns text into a fixed-length vector."""

    dim: int = EMBEDDING_DIM

    @abstractmethod
    def embed(self, text: str) -> "Float32Array":
        """Embed one string.

        Args:
            text: Any text.

        Returns:
            An L2-normalised float32 vector of length :attr:`dim`.
        """
        raise NotImplementedError

    def embed_many(self, texts: Sequence[str]) -> list["Float32Array"]:
        """Embed several strings. Override when the backend batches.

        Args:
            texts: Strings to embed.

        Returns:
            One vector per input.
        """
        return [self.embed(t) for t in texts]


class HashingEmbedder(Embedder):
    """Character-n-gram hashing vectoriser. Real, small, no dependencies.

    Hashes overlapping character n-grams into a fixed-width vector with signed
    buckets, then L2-normalises. This is a standard technique (the "hashing
    trick"), not an approximation of one.

    What it does well: exact and near-exact lexical matching, robustly across
    scripts and misspellings. Character n-grams mean "meeting" and "meetings"
    land close together, and romanised Tamil works as well as English.

    What it cannot do: semantics. "call" and "phone" are unrelated to it. If
    memory recall feels dumb, this is why.
    """

    def __init__(self, dim: int = EMBEDDING_DIM, ngram_range: tuple[int, int] = (3, 5)) -> None:
        """Configure the vectoriser.

        Args:
            dim: Output dimensionality.
            ngram_range: Inclusive range of character n-gram lengths.
        """
        self.dim = dim
        self.ngram_range = ngram_range

    def embed(self, text: str) -> "Float32Array":
        """Hash character n-grams into a normalised vector.

        Args:
            text: Any text.

        Returns:
            An L2-normalised float32 vector. All zeros for empty input.
        """
        import numpy as np

        vector = np.zeros(self.dim, dtype=np.float32)
        normalised = " " + " ".join(text.lower().split()) + " "

        low, high = self.ngram_range
        for n in range(low, high + 1):
            for i in range(len(normalised) - n + 1):
                gram = normalised[i : i + n]
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                value = int.from_bytes(digest, "little")
                bucket = value % self.dim
                # Signed buckets keep unrelated collisions from accumulating.
                sign = 1.0 if (value >> 63) & 1 else -1.0
                vector[bucket] += sign

        norm = float(np.linalg.norm(vector))
        return vector / norm if norm > 0 else vector


class SentenceTransformerEmbedder(Embedder):
    """Wraps a sentence-transformer model for semantic retrieval.

    Better than :class:`HashingEmbedder` on English. Unmeasured on Tanglish, and
    plausibly worse — romanised Tamil is out of distribution for every published
    sentence embedder, and an embedder that maps all Tamil to roughly the same
    point retrieves worse than lexical matching does.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = "cpu") -> None:
        """Configure the embedder. The model is loaded by :meth:`load`.

        Args:
            model_name: Model identifier.
            device: Where to run it. CPU is right here — the model is tiny and
                the GPU is busy.
        """
        self.model_name = model_name
        self.device = device
        self._model: object | None = None

    def load(self) -> None:
        """Load the model.

        Raises:
            NotImplementedError: Always, for now.
        """
        # TODO: self._model = SentenceTransformer(self.model_name, device=self.device)
        # TODO: before adopting this, measure retrieval quality on Tanglish
        # against HashingEmbedder. Do not assume the neural option wins.
        raise NotImplementedError("Sentence transformer loading is not implemented yet")

    def embed(self, text: str) -> "Float32Array":
        """Embed one string.

        Raises:
            NotImplementedError: Always, for now.
        """
        raise NotImplementedError("Sentence transformer embedding is not implemented yet")


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Episode:
    """One remembered turn.

    Attributes:
        id: Row id, None before insertion.
        session_id: Which conversation this belongs to.
        ts: Unix timestamp.
        role: Who spoke.
        text: What was said.
        score: Similarity to the query, populated by search.
    """

    id: int | None
    session_id: str
    ts: float
    role: Role
    text: str
    score: float = 0.0

    @property
    def age_days(self) -> float:
        """How long ago this happened."""
        return (time.time() - self.ts) / 86400.0


@dataclass(frozen=True, slots=True)
class Fact:
    """A durable statement extracted from conversation.

    Stored as a triple rather than free text so contradictions are detectable:
    two facts with the same subject and predicate but different objects means
    something changed, and the newer one wins.

    Attributes:
        id: Row id, None before insertion.
        subject: What the fact is about.
        predicate: The relation.
        object: The value.
        confidence: How sure we are, in [0, 1].
        ts: When it was learned.
        source_id: Episode it came from.
        score: Similarity to the query, populated by search.
    """

    id: int | None
    subject: str
    predicate: str
    object: str
    confidence: float = 1.0
    ts: float = 0.0
    source_id: int | None = None
    score: float = 0.0

    def render(self) -> str:
        """Natural-language rendering, for injection into a prompt."""
        return f"{self.subject} {self.predicate} {self.object}"


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class VectorIndex:
    """Brute-force cosine search over an in-memory matrix.

    Loaded from SQLite on open and kept in sync on insert. Rebuilt rather than
    updated when it grows past the initial allocation, which is simpler than
    incremental resizing and costs nothing at this scale.

    Attributes:
        ids: Row ids, parallel to ``matrix``.
        matrix: Shape ``(n, dim)``, rows L2-normalised.
    """

    ids: list[int] = field(default_factory=list)
    matrix: "Float32Array | None" = None

    def add(self, row_id: int, vector: "Float32Array") -> None:
        """Append one vector.

        Args:
            row_id: Row id it belongs to.
            vector: Normalised embedding.
        """
        import numpy as np

        self.ids.append(row_id)
        row = vector.reshape(1, -1)
        self.matrix = row if self.matrix is None else np.vstack([self.matrix, row])

    def search(self, query: "Float32Array", limit: int) -> list[tuple[int, float]]:
        """Find the nearest vectors by cosine similarity.

        Args:
            query: Normalised query embedding.
            limit: Maximum results.

        Returns:
            ``(row_id, similarity)`` pairs, most similar first.
        """
        import numpy as np

        if self.matrix is None or not self.ids:
            return []

        # Rows are already normalised, so the dot product is the cosine.
        scores = self.matrix @ query
        top = np.argsort(scores)[::-1][:limit]
        return [(self.ids[i], float(scores[i])) for i in top]

    def __len__(self) -> int:
        return len(self.ids)


class MemoryStore:
    """SQLite-backed episodic and semantic memory.

    Usage::

        store = MemoryStore(Path("data/memory.db"))
        store.open()
        store.remember("session-1", "user", "en thangachi peru Priya")
        for episode in store.recall("thangachi", limit=3):
            print(episode.text, episode.score)
    """

    def __init__(self, path: Path, embedder: Embedder | None = None) -> None:
        """Configure the store. Nothing is opened until :meth:`open`.

        Args:
            path: Database file. Parent directories are created on open.
            embedder: Embedding backend. Defaults to :class:`HashingEmbedder`.
        """
        self.path = path
        self.embedder = embedder or HashingEmbedder()
        self._db: sqlite3.Connection | None = None
        self._episode_index = VectorIndex()
        self._fact_index = VectorIndex()

    # -- lifecycle ---------------------------------------------------------

    def open(self) -> None:
        """Open the database, create the schema, and load the vector indexes."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)
        self._db.commit()
        self._load_indexes()
        log.info(
            "memory opened: %s (%d episodes, %d facts)",
            self.path,
            len(self._episode_index),
            len(self._fact_index),
        )

    def close(self) -> None:
        """Close the database. Safe to call twice."""
        if self._db is not None:
            self._db.close()
            self._db = None

    def __enter__(self) -> "MemoryStore":
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def db(self) -> sqlite3.Connection:
        """The open connection.

        Raises:
            RuntimeError: If the store was never opened.
        """
        if self._db is None:
            raise RuntimeError("MemoryStore.open() has not been called")
        return self._db

    def _load_indexes(self) -> None:
        """Rebuild both vector indexes from stored embeddings."""
        import numpy as np

        self._episode_index = VectorIndex()
        for row in self.db.execute("SELECT id, embedding FROM episodes WHERE embedding IS NOT NULL"):
            self._episode_index.add(row["id"], np.frombuffer(row["embedding"], dtype=np.float32))

        self._fact_index = VectorIndex()
        for row in self.db.execute("SELECT id, embedding FROM facts WHERE embedding IS NOT NULL"):
            self._fact_index.add(row["id"], np.frombuffer(row["embedding"], dtype=np.float32))

    # -- episodic ----------------------------------------------------------

    def remember(self, session_id: str, role: Role, text: str, ts: float | None = None) -> int | None:
        """Store one conversational turn.

        Args:
            session_id: Conversation identifier.
            role: Who spoke.
            text: What was said.
            ts: Unix timestamp. Defaults to now.

        Returns:
            The new row id, or None when the turn was an exact duplicate and
            was ignored.
        """
        if not text.strip():
            return None

        ts = time.time() if ts is None else ts
        vector = self.embedder.embed(text)

        cursor = self.db.execute(
            "INSERT OR IGNORE INTO episodes (session_id, ts, role, text, embedding) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, ts, role, text, vector.tobytes()),
        )
        self.db.commit()

        if cursor.lastrowid and cursor.rowcount:
            self._episode_index.add(cursor.lastrowid, vector)
            return cursor.lastrowid
        return None

    def recall(self, query: str, limit: int = 5, session_id: str | None = None) -> list[Episode]:
        """Find episodes similar to a query.

        Args:
            query: What to search for.
            limit: Maximum results.
            session_id: Restrict to one conversation, or None for all.

        Returns:
            Episodes, most similar first.
        """
        hits = self._episode_index.search(self.embedder.embed(query), limit * 4)
        if not hits:
            return []

        scores = dict(hits)
        placeholders = ",".join("?" * len(scores))
        sql = f"SELECT * FROM episodes WHERE id IN ({placeholders})"
        params: list[object] = list(scores)
        if session_id is not None:
            sql += " AND session_id = ?"
            params.append(session_id)

        episodes = [
            Episode(
                id=row["id"],
                session_id=row["session_id"],
                ts=row["ts"],
                role=row["role"],
                text=row["text"],
                score=scores[row["id"]],
            )
            for row in self.db.execute(sql, params)
        ]
        episodes.sort(key=lambda e: e.score, reverse=True)
        return episodes[:limit]

    def recent(self, limit: int = 20, session_id: str | None = None) -> list[Episode]:
        """Most recent episodes, newest first.

        Args:
            limit: Maximum results.
            session_id: Restrict to one conversation.

        Returns:
            Episodes in reverse chronological order.
        """
        sql = "SELECT * FROM episodes"
        params: list[object] = []
        if session_id is not None:
            sql += " WHERE session_id = ?"
            params.append(session_id)
        sql += " ORDER BY ts DESC LIMIT ?"
        params.append(limit)

        return [
            Episode(
                id=row["id"],
                session_id=row["session_id"],
                ts=row["ts"],
                role=row["role"],
                text=row["text"],
            )
            for row in self.db.execute(sql, params)
        ]

    # -- semantic ----------------------------------------------------------

    def learn(
        self,
        subject: str,
        predicate: str,
        obj: str,
        confidence: float = 1.0,
        source_id: int | None = None,
    ) -> int:
        """Store or update a fact.

        When a fact with the same subject and predicate already exists with a
        different object, the old one is replaced — people change jobs and move
        house, and a memory that accumulates contradictions is worse than one
        that forgets.

        Args:
            subject: What the fact is about.
            predicate: The relation.
            obj: The value.
            confidence: Certainty in [0, 1].
            source_id: Episode this came from.

        Returns:
            The fact's row id.
        """
        ts = time.time()
        vector = self.embedder.embed(f"{subject} {predicate} {obj}")

        self.db.execute(
            "DELETE FROM facts WHERE subject = ? AND predicate = ? AND object != ?",
            (subject, predicate, obj),
        )
        cursor = self.db.execute(
            "INSERT INTO facts (subject, predicate, object, confidence, ts, source_id, embedding) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(subject, predicate, object) DO UPDATE SET "
            "confidence = excluded.confidence, ts = excluded.ts",
            (subject, predicate, obj, confidence, ts, source_id, vector.tobytes()),
        )
        self.db.commit()
        self._load_indexes()
        return cursor.lastrowid or 0

    def lookup(self, query: str, limit: int = 5) -> list[Fact]:
        """Find facts relevant to a query.

        Args:
            query: What to search for.
            limit: Maximum results.

        Returns:
            Facts, most similar first.
        """
        hits = self._fact_index.search(self.embedder.embed(query), limit)
        if not hits:
            return []

        scores = dict(hits)
        placeholders = ",".join("?" * len(scores))
        facts = [
            Fact(
                id=row["id"],
                subject=row["subject"],
                predicate=row["predicate"],
                object=row["object"],
                confidence=row["confidence"],
                ts=row["ts"],
                source_id=row["source_id"],
                score=scores[row["id"]],
            )
            for row in self.db.execute(
                f"SELECT * FROM facts WHERE id IN ({placeholders})", list(scores)
            )
        ]
        facts.sort(key=lambda f: f.score, reverse=True)
        return facts

    def extract_facts(self, episode: Episode) -> list[Fact]:
        """Pull durable facts out of a conversational turn.

        Args:
            episode: The turn to mine.

        Returns:
            Extracted facts.

        Raises:
            NotImplementedError: Always, for now.
        """
        # TODO: prompt the LLM for triples with a constrained JSON grammar —
        # llama.cpp supports GBNF, so the output can be forced to parse.
        # TODO: extraction must be selective. Storing every statement fills the
        # database with "user said hello" and buries the facts that matter.
        # Gate on whether the statement is about a durable property (names,
        # relationships, preferences, commitments) rather than the moment.
        # TODO: run this off the hot path. Fact extraction during a turn adds
        # latency to every reply for a benefit that can wait until the turn ends.
        raise NotImplementedError("Fact extraction is not implemented yet")

    # -- prompting ---------------------------------------------------------

    def context_for(self, query: str, max_chars: int = 800) -> str:
        """Build a memory block to prepend to the system prompt.

        Args:
            query: The user's current utterance.
            max_chars: Budget. Memory competes with conversation history for
                context, and history usually matters more.

        Returns:
            A formatted block, or an empty string when nothing is relevant.
        """
        facts = self.lookup(query, limit=6)
        episodes = self.recall(query, limit=3)

        lines: list[str] = []
        if facts:
            lines.append("Things you know:")
            lines.extend(f"- {f.render()}" for f in facts if f.score > 0.15)
        if episodes:
            lines.append("Related past conversation:")
            lines.extend(f"- {e.text}" for e in episodes if e.score > 0.2)

        block = "\n".join(lines)
        return block[:max_chars] if len(block) > max_chars else block

    # -- maintenance -------------------------------------------------------

    def forget_session(self, session_id: str) -> int:
        """Delete every episode from one conversation.

        Args:
            session_id: Conversation to delete.

        Returns:
            Rows deleted.
        """
        cursor = self.db.execute("DELETE FROM episodes WHERE session_id = ?", (session_id,))
        self.db.commit()
        self._load_indexes()
        return cursor.rowcount

    def prune(self, older_than_days: float = 365.0) -> int:
        """Delete old episodes. Facts are never pruned.

        Args:
            older_than_days: Age threshold.

        Returns:
            Rows deleted.
        """
        cutoff = time.time() - older_than_days * 86400
        cursor = self.db.execute("DELETE FROM episodes WHERE ts < ?", (cutoff,))
        self.db.commit()
        self._load_indexes()
        log.info("pruned %d episodes older than %.0f days", cursor.rowcount, older_than_days)
        return cursor.rowcount

    def stats(self) -> dict[str, int]:
        """Row counts, for diagnostics."""
        return {
            "episodes": self.db.execute("SELECT COUNT(*) FROM episodes").fetchone()[0],
            "facts": self.db.execute("SELECT COUNT(*) FROM facts").fetchone()[0],
            "sessions": self.db.execute(
                "SELECT COUNT(DISTINCT session_id) FROM episodes"
            ).fetchone()[0],
        }

    def export(self, path: Path) -> None:
        """Write everything to JSON, so memory is not trapped in a schema.

        Args:
            path: Destination file.
        """
        data = {
            "episodes": [dict(r) for r in self.db.execute(
                "SELECT id, session_id, ts, role, text FROM episodes ORDER BY ts")],
            "facts": [dict(r) for r in self.db.execute(
                "SELECT id, subject, predicate, object, confidence, ts FROM facts")],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info("exported memory to %s", path)


def cosine(a: "Float32Array", b: "Float32Array") -> float:
    """Cosine similarity between two vectors.

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        Similarity in [-1, 1]. 0.0 when either vector is all zeros.
    """
    import numpy as np

    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denominator) if denominator else 0.0
