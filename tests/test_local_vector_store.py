"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Tests for the local SQLite/NumPy vector store.
Uses a temporary database per test to stay isolated.
"""

import unittest
import sys
import os
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from local_vector_store import LocalVectorStore


class TestLocalVectorStore(unittest.TestCase):
    """Test cases for LocalVectorStore."""

    def setUp(self):
        """Create a fresh store with a temporary database."""
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "test.db")
        self.store = LocalVectorStore(
            db_path=self.db_path,
            embedding_dimension=4,
            similarity_metric="cosine",
        )
        assert self.store.connect()

    def tearDown(self):
        self.store.disconnect()
        self.tmpdir.cleanup()

    def test_insert_and_count(self):
        self.assertTrue(self.store.insert_embedding("a", [1, 0, 0, 0]))
        self.assertTrue(self.store.insert_embedding("b", [0, 1, 0, 0]))
        self.assertEqual(self.store.count(), 2)

    def test_duplicate_id_rejected(self):
        self.assertTrue(self.store.insert_embedding("a", [1, 0, 0, 0]))
        self.assertFalse(self.store.insert_embedding("a", [1, 0, 0, 0]))
        self.assertEqual(self.store.count(), 1)

    def test_dimension_mismatch_rejected(self):
        self.assertFalse(self.store.insert_embedding("bad", [1, 0, 0]))
        self.assertEqual(self.store.count(), 0)

    def test_search_returns_best_match_first(self):
        self.store.insert_embedding("same", [1, 0, 0, 0], {"name": "same"})
        self.store.insert_embedding("near", [0.95, 0.05, 0, 0])
        self.store.insert_embedding("far", [0, 1, 0, 0])

        matches = self.store.search_similar(
            [1, 0, 0, 0], top_k=3, similarity_threshold=0.5)
        self.assertGreaterEqual(len(matches), 2)
        self.assertEqual(matches[0][0], "same")
        self.assertAlmostEqual(matches[0][1], 1.0, places=5)

    def test_search_respects_threshold(self):
        self.store.insert_embedding("far", [0, 1, 0, 0])
        matches = self.store.search_similar(
            [1, 0, 0, 0], top_k=5, similarity_threshold=0.99)
        self.assertEqual(len(matches), 0)

    def test_delete(self):
        self.store.insert_embedding("del", [1, 0, 0, 0])
        self.assertTrue(self.store.delete_embedding("del"))
        self.assertFalse(self.store.delete_embedding("del"))
        self.assertEqual(self.store.count(), 0)

    def test_get_embedding(self):
        self.store.insert_embedding("g", [1, 2, 3, 4], {"k": "v"})
        result = self.store.get_embedding("g")
        self.assertIsNotNone(result)
        vector, metadata = result
        self.assertEqual(vector, [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(metadata, {"k": "v"})

    def test_get_embedding_missing(self):
        self.assertIsNone(self.store.get_embedding("nope"))

    def test_list_embeddings(self):
        self.store.insert_embedding("l1", [1, 0, 0, 0], {"n": 1})
        self.store.insert_embedding("l2", [0, 1, 0, 0], {"n": 2})
        items = self.store.list_embeddings(limit=10, offset=0)
        self.assertEqual(len(items), 2)
        ids = {item["embedding_id"] for item in items}
        self.assertEqual(ids, {"l1", "l2"})

    def test_list_embeddings_pagination(self):
        for i in range(5):
            self.store.insert_embedding(f"p{i}", [1, 0, 0, 0])
        page1 = self.store.list_embeddings(limit=2, offset=0)
        page2 = self.store.list_embeddings(limit=2, offset=2)
        self.assertEqual(len(page1), 2)
        self.assertEqual(len(page2), 2)
        ids1 = {x["embedding_id"] for x in page1}
        ids2 = {x["embedding_id"] for x in page2}
        self.assertFalse(ids1 & ids2, "pages must not overlap")

    def test_stats(self):
        self.store.insert_embedding("s", [1, 0, 0, 0])
        stats = self.store.get_collection_stats()
        self.assertEqual(stats["total_embeddings"], 1)
        self.assertEqual(stats["embedding_dimension"], 4)
        self.assertEqual(stats["backend"], "local")

    def test_persistence_across_reconnect(self):
        """Data must survive a disconnect/reconnect cycle."""
        self.store.insert_embedding("persist", [1, 0, 0, 0], {"x": 1})
        self.store.disconnect()
        store2 = LocalVectorStore(
            db_path=self.db_path, embedding_dimension=4)
        self.assertTrue(store2.connect())
        self.assertEqual(store2.count(), 1)
        got = store2.get_embedding("persist")
        self.assertIsNotNone(got)
        store2.disconnect()
        # reconnect the original for tearDown safety
        self.store.connect()

    def test_euclidean_metric(self):
        store = LocalVectorStore(
            db_path=os.path.join(self.tmpdir.name, "euc.db"),
            embedding_dimension=2,
            similarity_metric="euclidean")
        assert store.connect()
        store.insert_embedding("near", [0, 0])
        store.insert_embedding("far", [10, 10])
        matches = store.search_similar([0, 0], top_k=2,
                                       similarity_threshold=0.0)
        self.assertEqual(matches[0][0], "near")
        store.disconnect()


if __name__ == '__main__':
    unittest.main()
