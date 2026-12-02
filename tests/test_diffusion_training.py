import math
import unittest

from transformer.diffusion_lab import train_toy_diffusion


class ToyDiffusionTrainingTests(unittest.TestCase):
    def test_trains_noise_predictor_and_generates_samples(self):
        result = train_toy_diffusion(steps=500, timesteps=6, batch_size=16, seed=13)
        self.assertEqual(len(result["generated_samples"]), 32)
        self.assertEqual(result["generated_distribution"]["count"], 256)
        self.assertTrue(math.isfinite(result["final_noise_prediction_mse"]))
        self.assertTrue(math.isfinite(result["generated_distribution"]["mean"]))
        self.assertTrue(math.isfinite(result["generated_distribution"]["std"]))
        self.assertEqual(result["loss_history"][-1]["step"], 500)

    def test_training_is_reproducible(self):
        first = train_toy_diffusion(steps=500, timesteps=5, batch_size=16, seed=3)
        second = train_toy_diffusion(steps=500, timesteps=5, batch_size=16, seed=3)
        self.assertEqual(first, second)

    def test_rejects_invalid_training_parameters(self):
        with self.assertRaises(ValueError):
            train_toy_diffusion(steps=100)
        with self.assertRaises(ValueError):
            train_toy_diffusion(timesteps=2)


if __name__ == "__main__":
    unittest.main()
