import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import backend.main as main


class VectorStoreApiTests(unittest.TestCase):
    def test_authenticated_users_can_only_access_their_own_vectors(self):
        with tempfile.TemporaryDirectory() as folder:
            database = Path(folder) / "api.sqlite3"
            with patch.object(main, "DB_PATH", database), patch.dict(
                os.environ, {"AUTH_SECRET": "vector-store-test-secret-" * 2}
            ):
                client = TestClient(main.app)
                first = client.post("/api/auth/register", json={
                    "username": "vector_user_a", "password": "a-strong-password-123"
                })
                second = client.post("/api/auth/register", json={
                    "username": "vector_user_b", "password": "another-strong-password-456"
                })
                self.assertEqual(first.status_code, 200)
                self.assertEqual(second.status_code, 200)
                token_a = first.json()["access_token"]
                token_b = second.json()["access_token"]
                payload = {"document_id": "private-1", "text": "Cats are pets", "vector": [1.0, 0.0]}
                stored = client.post("/api/vector-store/upsert", json=payload,
                                     headers={"Authorization": "Bearer " + token_a})
                self.assertEqual(stored.status_code, 200)
                search_a = client.post("/api/vector-store/search", json={"vector": [1, 0]},
                                       headers={"Authorization": "Bearer " + token_a})
                search_b = client.post("/api/vector-store/search", json={"vector": [1, 0]},
                                       headers={"Authorization": "Bearer " + token_b})
                self.assertEqual(search_a.json()["stored_count"], 1)
                self.assertEqual(search_a.json()["results"][0]["document_id"], "private-1")
                self.assertEqual(search_b.json()["stored_count"], 0)

    def test_vector_store_requires_authentication(self):
        client = TestClient(main.app)
        response = client.post("/api/vector-store/search", json={"vector": [1, 0]})
        self.assertEqual(response.status_code, 401)


if __name__ == "__main__":
    unittest.main()
