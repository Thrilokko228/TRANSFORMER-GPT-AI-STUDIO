import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import backend.main as api


class AccountApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_patch = patch.object(api, "DB_PATH", Path(self.temp_dir.name) / "test.sqlite3")
        self.db_patch.start()
        self.env_patch = patch.dict(os.environ, {"AUTH_SECRET": "integration-test-secret-" * 2})
        self.env_patch.start()
        self.client = TestClient(api.app)

    def tearDown(self):
        self.client.close()
        self.env_patch.stop()
        self.db_patch.stop()
        self.temp_dir.cleanup()

    def register(self, username):
        return self.client.post("/api/auth/register", json={
            "username": username,
            "password": "a-secure-password-123"
        })

    def test_registration_login_and_user_progress_isolation(self):
        first = self.register("learner_one")
        self.assertEqual(first.status_code, 200)
        token_a = first.json()["access_token"]
        headers_a = {"Authorization": "Bearer " + token_a}
        saved = self.client.post("/api/progress", headers=headers_a,
                                 json={"lesson_id": "attention", "completed": True})
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(self.client.get("/api/progress", headers=headers_a).json()["completed_count"], 1)

        second = self.register("learner_two")
        self.assertEqual(second.status_code, 200)
        headers_b = {"Authorization": "Bearer " + second.json()["access_token"]}
        self.assertEqual(self.client.get("/api/progress", headers=headers_b).json()["tracked_count"], 0)
        self.assertEqual(self.client.get("/api/progress").json()["tracked_count"], 0)

        login = self.client.post("/api/auth/login", json={
            "username": "LEARNER_ONE", "password": "a-secure-password-123"
        })
        self.assertEqual(login.status_code, 200)
        self.assertEqual(login.json()["user"]["username"], "learner_one")

    def test_duplicate_username_and_wrong_password_are_rejected(self):
        self.assertEqual(self.register("learner_one").status_code, 200)
        self.assertEqual(self.register("LEARNER_ONE").status_code, 409)
        response = self.client.post("/api/auth/login", json={
            "username": "learner_one", "password": "incorrect-password"
        })
        self.assertEqual(response.status_code, 401)

    def test_registration_fails_closed_without_signing_secret(self):
        with patch.dict(os.environ, {"AUTH_SECRET": ""}):
            response = self.register("learner_one")
        self.assertEqual(response.status_code, 503)


if __name__ == "__main__":
    unittest.main()
