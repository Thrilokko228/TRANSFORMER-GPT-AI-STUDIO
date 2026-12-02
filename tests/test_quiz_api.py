import unittest

from fastapi.testclient import TestClient

from backend.main import app


class QuizApiTests(unittest.TestCase):
    def test_quiz_returns_complete_valid_question_bank(self):
        with TestClient(app) as client:
            response = client.get("/api/quiz")
        self.assertEqual(response.status_code, 200)
        questions = response.json()["questions"]
        self.assertGreaterEqual(len(questions), 28)
        ids = [question["id"] for question in questions]
        self.assertEqual(len(ids), len(set(ids)))
        for question in questions:
            self.assertEqual(len(question["options"]), 4)
            self.assertGreaterEqual(question["answer"], 0)
            self.assertLess(question["answer"], len(question["options"]))
            self.assertTrue(question["explanation"].strip())


if __name__ == "__main__":
    unittest.main()
