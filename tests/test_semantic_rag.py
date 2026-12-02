import unittest
import numpy as np

from transformer.semantic_rag import chunk_documents, rank_embeddings


class SemanticRagTests(unittest.TestCase):
    def test_chunk_documents_preserves_source_and_ids(self):
        docs = "one two three four five six seven eight nine ten eleven twelve\nsecond paragraph has its own source and more words"
        chunks = chunk_documents(docs, chunk_size=10)
        self.assertEqual(chunks[0]["id"], "S1-C1")
        self.assertEqual(chunks[-1]["source"], 2)
        self.assertTrue(all(item["text"] for item in chunks))

    def test_chunk_documents_rejects_empty_input_and_invalid_size(self):
        with self.assertRaises(ValueError):
            chunk_documents("  ")
        with self.assertRaises(ValueError):
            chunk_documents("a document", chunk_size=5)

    def test_semantic_ranking_orders_by_cosine_similarity(self):
        chunks = [
            {"id": "S1-C1", "source": 1, "text": "matches query"},
            {"id": "S2-C1", "source": 2, "text": "unrelated"},
        ]
        ranked = rank_embeddings(chunks, [[1, 0], [0, 1]], [0.9, 0.1], top_k=2)
        self.assertEqual(ranked[0]["id"], "S1-C1")
        self.assertGreater(ranked[0]["score"], ranked[1]["score"])

    def test_semantic_ranking_rejects_bad_vectors(self):
        chunks = [{"id": "S1-C1", "source": 1, "text": "text"}]
        with self.assertRaises(ValueError):
            rank_embeddings(chunks, [[1, 0]], [0, 0], top_k=1)
        with self.assertRaises(ValueError):
            rank_embeddings(chunks, [[float("nan"), 0]], [1, 0], top_k=1)


if __name__ == "__main__":
    unittest.main()
