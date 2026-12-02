import unittest

from fastapi.testclient import TestClient

from backend.main import app


class LearningApiSmokeTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()

    def test_health_and_numerical_regression_routes(self):
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        regression = self.client.post("/api/ml/linear-regression", json={
            "x": [1, 2, 3], "y": [2, 4, 6]
        })
        self.assertEqual(regression.status_code, 200)
        self.assertAlmostEqual(regression.json()["slope"], 2.0)

    def test_lstm_and_gru_training_routes(self):
        sequences = [[[0], [0]], [[1], [0]], [[0], [1]], [[1], [1]]]
        labels = [0, 1, 1, 1]
        for endpoint in ("/api/deep-learning/lstm", "/api/deep-learning/gru"):
            with self.subTest(endpoint=endpoint):
                response = self.client.post(endpoint, json={
                    "sequences": sequences, "labels": labels,
                    "epochs": 100, "learning_rate": 0.05, "hidden_size": 4, "seed": 5
                })
                self.assertEqual(response.status_code, 200, response.text)
                self.assertIn("accuracy", response.json())
                self.assertEqual(len(response.json()["predictions"]), 4)

    def test_generative_model_routes(self):
        forward = self.client.post("/api/generative/diffusion-forward", json={
            "samples": [0.1, 0.2, 0.3, 0.4], "timesteps": 4, "seed": 5
        })
        self.assertEqual(forward.status_code, 200, forward.text)
        self.assertEqual(len(forward.json()["trajectory"]), 4)

        gan = self.client.post("/api/generative/toy-gan", json={
            "steps": 100, "batch_size": 8, "learning_rate": 0.005, "seed": 5
        })
        self.assertEqual(gan.status_code, 200, gan.text)
        self.assertIn("generated_distribution", gan.json())

        diffusion = self.client.post("/api/generative/diffusion-train", json={
            "steps": 500, "timesteps": 4, "batch_size": 16, "learning_rate": 0.01, "seed": 5
        })
        self.assertEqual(diffusion.status_code, 200, diffusion.text)
        self.assertIn("generated_samples", diffusion.json())


if __name__ == "__main__":
    unittest.main()
