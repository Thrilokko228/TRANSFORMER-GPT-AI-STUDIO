import unittest
from types import SimpleNamespace
from unittest.mock import patch, MagicMock
import numpy as np

from transformer.semantic_rag import chunk_documents, rank_embeddings, answer_with_semantic_rag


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

    def test_semantic_answer_uses_retrieved_sources_and_flags_unknown_citations(self):
        client = MagicMock()
        client.models.embed_content.side_effect = [
            SimpleNamespace(embeddings=[
                SimpleNamespace(values=[1.0, 0.0]),
                SimpleNamespace(values=[0.0, 1.0]),
            ]),
            SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])]),
        ]
        client.models.generate_content.return_value = SimpleNamespace(
            text="The first document supports the answer [S1-C1]. [S9-C9]"
        )
        with patch("google.genai.Client", return_value=client):
            result = answer_with_semantic_rag(
                "First document has enough words to form a chunk for testing.\\n"
                "Second document has other content and enough words to form a chunk.",
                "What does the first document say?", chunk_size=10, top_k=2,
                api_key="test-key", generation_model="test-model"
            )
        self.assertEqual(result["sources"][0]["id"], "S1-C1")
        self.assertEqual(result["citation_ids"], ["S1-C1", "S9-C9"])
        self.assertEqual(result["unknown_citations"], ["S9-C9"])
        self.assertIn("[S1-C1]", result["context"])

    def test_semantic_ranking_rejects_bad_vectors(self):
        chunks = [{"id": "S1-C1", "source": 1, "text": "text"}]
        with self.assertRaises(ValueError):
            rank_embeddings(chunks, [[1, 0]], [0, 0], top_k=1)
        with self.assertRaises(ValueError):
            rank_embeddings(chunks, [[float("nan"), 0]], [1, 0], top_k=1)


if __name__ == "__main__":
    unittest.main()
