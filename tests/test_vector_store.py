import tempfile
import unittest
from pathlib import Path

from transformer.vector_store import delete_document, search_documents, upsert_document


class PersistentVectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Path(self.temp_dir.name) / "vectors.sqlite3"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_upsert_search_and_update_document(self):
        upsert_document(self.database, "user-a", "doc-1", "Cats purr", [1, 0, 0], {"topic": "pets"})
        upsert_document(self.database, "user-a", "doc-2", "Cars drive", [0, 1, 0])
        result = search_documents(self.database, "user-a", [0.9, 0.1, 0], top_k=2)
        self.assertEqual(result["results"][0]["document_id"], "doc-1")
        self.assertAlmostEqual(result["results"][0]["score"], 0.993884, places=5)
        updated = upsert_document(self.database, "user-a", "doc-1", "Cats sleep", [1, 0, 0])
        self.assertEqual(updated["user_document_count"], 2)
        self.assertEqual(search_documents(self.database, "user-a", [1, 0, 0])["stored_count"], 2)

    def test_documents_are_isolated_by_user(self):
        upsert_document(self.database, "user-a", "private", "Private text", [1, 0])
        result = search_documents(self.database, "user-b", [1, 0])
        self.assertEqual(result["stored_count"], 0)
        self.assertFalse(delete_document(self.database, "user-b", "private")["deleted"])
        self.assertEqual(search_documents(self.database, "user-a", [1, 0])["stored_count"], 1)

    def test_delete_document(self):
        upsert_document(self.database, "user-a", "doc", "Some text", [0, 1])
        self.assertTrue(delete_document(self.database, "user-a", "doc")["deleted"])
        self.assertFalse(delete_document(self.database, "user-a", "doc")["deleted"])

    def test_rejects_invalid_vectors_and_dimensions(self):
        for vector in ([0, 0], [1, float("nan")], [1], [1] * 769):
            with self.subTest(vector=vector):
                with self.assertRaises(ValueError):
                    upsert_document(self.database, "user-a", "doc", "Text", vector)
        upsert_document(self.database, "user-a", "other-dimension", "Text", [1, 0, 0])
        result = search_documents(self.database, "user-a", [1, 0])
        self.assertEqual(result["matched_count"], 0)

    def test_validates_top_k_and_text(self):
        with self.assertRaises(ValueError):
            search_documents(self.database, "user-a", [1, 0], top_k=11)
        with self.assertRaises(ValueError):
            upsert_document(self.database, "user-a", "doc", " ", [1, 0])


if __name__ == "__main__":
    unittest.main()
