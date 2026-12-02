import unittest

import numpy as np

from transformer.diffusion_lab import diffuse_forward


class DiffusionForwardTests(unittest.TestCase):
    def test_forward_process_preserves_shape_and_adds_noise(self):
        original = [0.0, 0.5, 1.0, -0.5, 0.25]
        result = diffuse_forward(original, timesteps=10, seed=7)
        self.assertEqual(len(result["trajectory"]), 10)
        self.assertEqual(result["trajectory"][0]["values"].__len__(), len(original))
        self.assertEqual(result["trajectory"][-1]["timestep"], 10)
        self.assertEqual(result["original"], original)
        self.assertNotEqual(result["trajectory"][-1]["values"], original)
        self.assertLess(result["trajectory"][-1]["signal_scale"], result["trajectory"][0]["signal_scale"])

    def test_forward_process_is_reproducible(self):
        first = diffuse_forward([0.1, 0.2, 0.3, 0.4], timesteps=5, seed=99)
        second = diffuse_forward([0.1, 0.2, 0.3, 0.4], timesteps=5, seed=99)
        self.assertEqual(first, second)

    def test_rejects_invalid_schedule_and_input(self):
        with self.assertRaises(ValueError):
            diffuse_forward([1, 2, 3], timesteps=10)
        with self.assertRaises(ValueError):
            diffuse_forward([1, 2, 3, 4], timesteps=1)
        with self.assertRaises(ValueError):
            diffuse_forward([1, 2, 3, 4], beta_start=0.02, beta_end=0.01)


if __name__ == "__main__":
    unittest.main()
