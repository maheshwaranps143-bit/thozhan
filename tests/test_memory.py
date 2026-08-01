"""Persistent memory: the store, the embedder, and the retrieval path."""

from __future__ import annotations

import numpy as np
import pytest

from thozhan.memory import (
    EMBEDDING_DIM,
    Episode,
    Fact,
    HashingEmbedder,
    MemoryStore,
    SentenceTransformerEmbedder,
    VectorIndex,
    cosine,
)


class TestHashingEmbedder:
    def test_output_shape_and_normalisation(self) -> None:
        vector = HashingEmbedder().embed("naan meeting ku poren")
        assert vector.shape == (EMBEDDING_DIM,)
        assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)

    def test_deterministic(self) -> None:
        embedder = HashingEmbedder()
        assert np.allclose(embedder.embed("vanakkam"), embedder.embed("vanakkam"))

    def test_similar_strings_are_close(self) -> None:
        embedder = HashingEmbedder()
        near = cosine(embedder.embed("meeting"), embedder.embed("meetings"))
        far = cosine(embedder.embed("meeting"), embedder.embed("vanakkam"))
        assert near > far

    def test_works_on_tamil_script(self) -> None:
        # Character n-grams are script-agnostic, which is the reason to prefer
        # this over an English-trained sentence embedder here.
        vector = HashingEmbedder().embed("நான் போறேன்")
        assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)

    def test_empty_string_is_all_zeros(self) -> None:
        assert np.allclose(HashingEmbedder().embed(""), 0.0)

    def test_batch_embedding(self) -> None:
        vectors = HashingEmbedder().embed_many(["naan", "poren"])
        assert len(vectors) == 2


class TestVectorIndex:
    def test_empty_search(self) -> None:
        assert VectorIndex().search(np.zeros(4, dtype=np.float32), 5) == []

    def test_finds_the_nearest(self) -> None:
        index = VectorIndex()
        index.add(1, np.array([1.0, 0.0], dtype=np.float32))
        index.add(2, np.array([0.0, 1.0], dtype=np.float32))
        results = index.search(np.array([0.9, 0.1], dtype=np.float32), 1)
        assert results[0][0] == 1

    def test_respects_the_limit(self) -> None:
        index = VectorIndex()
        for i in range(10):
            index.add(i, np.array([1.0, float(i)], dtype=np.float32))
        assert len(index.search(np.array([1.0, 0.0], dtype=np.float32), 3)) == 3

    def test_length(self) -> None:
        index = VectorIndex()
        index.add(1, np.array([1.0], dtype=np.float32))
        assert len(index) == 1


class TestMemoryStore:
    @pytest.fixture
    def store(self, tmp_path):
        with MemoryStore(tmp_path / "memory.db") as store:
            yield store

    def test_unopened_store_raises(self, tmp_path) -> None:
        with pytest.raises(RuntimeError, match="open"):
            _ = MemoryStore(tmp_path / "memory.db").db

    def test_remember_and_recall(self, store: MemoryStore) -> None:
        store.remember("s1", "user", "en thangachi peru Priya")
        results = store.recall("thangachi")
        assert results
        assert "Priya" in results[0].text

    def test_empty_text_is_not_stored(self, store: MemoryStore) -> None:
        assert store.remember("s1", "user", "   ") is None
        assert store.stats()["episodes"] == 0

    def test_duplicates_are_ignored(self, store: MemoryStore) -> None:
        store.remember("s1", "user", "vanakkam", ts=1.0)
        store.remember("s1", "user", "vanakkam", ts=1.0)
        assert store.stats()["episodes"] == 1

    def test_recall_can_be_scoped_to_a_session(self, store: MemoryStore) -> None:
        store.remember("s1", "user", "meeting pathi pesinom")
        store.remember("s2", "user", "meeting pathi pesinom vera")
        assert all(e.session_id == "s1" for e in store.recall("meeting", session_id="s1"))

    def test_recent_is_reverse_chronological(self, store: MemoryStore) -> None:
        store.remember("s1", "user", "first", ts=100.0)
        store.remember("s1", "user", "second", ts=200.0)
        assert [e.text for e in store.recent()] == ["second", "first"]

    def test_learn_and_lookup(self, store: MemoryStore) -> None:
        store.learn("Priya", "is", "thangachi")
        facts = store.lookup("Priya")
        assert facts and facts[0].object == "thangachi"

    def test_contradicting_fact_replaces_the_old_one(self, store: MemoryStore) -> None:
        # People change jobs. A memory that accumulates contradictions is worse
        # than one that forgets.
        store.learn("user", "works at", "Zoho")
        store.learn("user", "works at", "Freshworks")
        objects = {f.object for f in store.lookup("user works at")}
        assert "Zoho" not in objects
        assert "Freshworks" in objects

    def test_relearning_the_same_fact_is_idempotent(self, store: MemoryStore) -> None:
        store.learn("user", "likes", "filter coffee")
        store.learn("user", "likes", "filter coffee")
        assert store.stats()["facts"] == 1

    def test_context_block_is_budgeted(self, store: MemoryStore) -> None:
        for i in range(20):
            store.learn(f"subject{i}", "is", f"a fairly long object value number {i}")
        context = store.context_for("subject", max_chars=100)
        assert len(context) <= 100

    def test_context_is_empty_when_nothing_matches(self, store: MemoryStore) -> None:
        assert store.context_for("completely unrelated query") == ""

    def test_forget_session(self, store: MemoryStore) -> None:
        store.remember("s1", "user", "one")
        store.remember("s2", "user", "two")
        assert store.forget_session("s1") == 1
        assert store.stats()["episodes"] == 1

    def test_prune_removes_old_episodes_but_not_facts(self, store: MemoryStore) -> None:
        import time

        store.remember("s1", "user", "ancient", ts=time.time() - 400 * 86400)
        store.remember("s1", "user", "recent")
        store.learn("user", "likes", "coffee")
        assert store.prune(older_than_days=365) == 1
        assert store.stats()["facts"] == 1

    def test_stats(self, store: MemoryStore) -> None:
        store.remember("s1", "user", "one")
        store.remember("s2", "user", "two")
        stats = store.stats()
        assert stats["episodes"] == 2
        assert stats["sessions"] == 2

    def test_export(self, store: MemoryStore, tmp_path) -> None:
        import json

        store.remember("s1", "user", "vanakkam")
        store.learn("user", "greets with", "vanakkam")
        path = tmp_path / "out" / "memory.json"
        store.export(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert len(data["episodes"]) == 1
        assert len(data["facts"]) == 1

    def test_reopening_preserves_data(self, tmp_path) -> None:
        path = tmp_path / "memory.db"
        with MemoryStore(path) as store:
            store.remember("s1", "user", "persisted across sessions")
        with MemoryStore(path) as store:
            assert store.recall("persisted")

    def test_close_is_idempotent(self, tmp_path) -> None:
        store = MemoryStore(tmp_path / "memory.db")
        store.open()
        store.close()
        store.close()


class TestFactRendering:
    def test_render(self) -> None:
        assert Fact(None, "Priya", "is", "thangachi").render() == "Priya is thangachi"


class TestEpisodeAge:
    def test_age_days(self) -> None:
        import time

        episode = Episode(None, "s1", time.time() - 86400, "user", "yesterday")
        assert episode.age_days == pytest.approx(1.0, abs=0.01)


class TestCosine:
    def test_identical_vectors(self) -> None:
        v = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        assert cosine(v, v) == pytest.approx(1.0)

    def test_orthogonal_vectors(self) -> None:
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0], dtype=np.float32)
        assert cosine(a, b) == pytest.approx(0.0)

    def test_zero_vector(self) -> None:
        assert cosine(np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32)) == 0.0


class TestStubs:
    def test_sentence_transformer_loading_raises(self) -> None:
        with pytest.raises(NotImplementedError):
            SentenceTransformerEmbedder().load()

    def test_fact_extraction_raises(self, tmp_path) -> None:
        with MemoryStore(tmp_path / "memory.db") as store:
            with pytest.raises(NotImplementedError):
                store.extract_facts(Episode(1, "s1", 0.0, "user", "en peru Nithesh"))
