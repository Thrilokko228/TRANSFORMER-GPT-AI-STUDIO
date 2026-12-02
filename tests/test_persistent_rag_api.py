import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
import backend.main as api


class PersistentRagApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_patch = patch.object(api, "DB_PATH", Path(self.temp_dir.name) / "vector-test.sqlite3")
        self.db_patch.start()
        self.env_patch = patch.dict(os.environ, {
            "AUTH_SECRET": "persistent-rag-test-secret-" * 2,
            "GEMINI_API_KEY": "test-key",
            "GEMINI_RAG_MODEL": "test-model",
        })
        self.env_patch.start()
        self.embed_patch = patch.object(
            api, "embed_texts",
            side_effect=lambda texts, task_type, api_key: [[1.0] + [0.0] * 767 for _ in texts]
        )
        self.embed_patch.start()
        self.answer_patch = patch.object(api, "generate_grounded_answer", return_value={
            "answer": "The indexed passage supports this [S1-C1].",
            "citation_ids": ["S1-C1"], "unknown_citations": [], "context": "[S1-C1] indexed passage"
        })
        self.answer_patch.start()
        self.client = TestClient(api.app)

    def tearDown(self):
        self.client.close()
        self.answer_patch.stop()
        self.embed_patch.stop()
        self.env_patch.stop()
        self.db_patch.stop()
        self.temp_dir.cleanup()

    def register(self, username):
        response = self.client.post("/api/auth/register", json={
            "username": username, "password": "a-secure-password-123"
        })
        self.assertEqual(response.status_code, 200)
        return {"Authorization": "Bearer " + response.json()["access_token"]}

    def test_persistent_vector_index_is_isolated_per_account(self):
        headers_a = self.register("rag_user_a")
        index = self.client.post("/api/rag/index", headers=headers_a, json={
            "documents": "This source passage contains enough words to be indexed.",
            "collection": "course-notes", "chunk_size": 40
        })
        self.assertEqual(index.status_code, 200)
        self.assertEqual(index.json()["indexed_chunks"], 1)

        headers_b = self.register("rag_user_b")
        hidden = self.client.post("/api/rag/query-index", headers=headers_b, json={
            "query": "What does the source say?", "collection": "course-notes", "top_k": 3
        })
        self.assertEqual(hidden.status_code, 404)

        result = self.client.post("/api/rag/query-index", headers=headers_a, json={
            "query": "What does the source say?", "collection": "course-notes", "top_k": 3
        })
        self.assertEqual(result.status_code, 200)
        self.assertIn("[S1-C1]", result.json()["answer"])
        self.assertEqual(result.json()["sources"][0]["id"], "S1-C1")


if __name__ == "__main__":
    unittest.main()
