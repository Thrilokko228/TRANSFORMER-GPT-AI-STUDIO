import unittest
from fastapi.testclient import TestClient
from backend.main import app, _RATE_EVENTS, _RATE_LIMITS


class RequestSafetyMiddlewareTests(unittest.TestCase):
    def setUp(self):
        _RATE_EVENTS.clear()
        self.client = TestClient(app)

    def tearDown(self):
        _RATE_EVENTS.clear()

    def test_rejects_oversized_content_length(self):
        response = self.client.post(
            "/api/math",
            content="{}",
            headers={"content-length": str(256 * 1024 + 1), "content-type": "application/json"},
        )
        self.assertEqual(response.status_code, 413)

    def test_applies_window_limit_and_retry_after(self):
        previous = _RATE_LIMITS["default"]
        _RATE_LIMITS["default"] = 1
        try:
            self.assertEqual(self.client.get("/api/health").status_code, 200)
            blocked = self.client.get("/api/health")
            self.assertEqual(blocked.status_code, 429)
            self.assertIn("Retry-After", blocked.headers)
        finally:
            _RATE_LIMITS["default"] = previous


if __name__ == "__main__":
    unittest.main()
