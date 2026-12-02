import math
import unittest

from transformer.gan_lab import train_toy_gan


class ToyGANTests(unittest.TestCase):
    def test_gan_training_returns_finite_generator_and_losses(self):
        result = train_toy_gan(steps=300, batch_size=32, learning_rate=0.005, seed=11)
        generated = result["generated_distribution"]
        self.assertTrue(math.isfinite(generated["mean"]))
        self.assertTrue(math.isfinite(generated["std"]))
        self.assertGreaterEqual(generated["std"], 0)
        self.assertEqual(len(result["loss_history"]), 21)
        self.assertTrue(all(math.isfinite(row["generator_loss"]) for row in result["loss_history"]))
        self.assertTrue(all(math.isfinite(row["discriminator_loss"]) for row in result["loss_history"]))

    def test_gan_training_is_reproducible(self):
        first = train_toy_gan(steps=100, batch_size=16, seed=7)
        second = train_toy_gan(steps=100, batch_size=16, seed=7)
        self.assertEqual(first, second)

    def test_rejects_invalid_training_parameters(self):
        with self.assertRaises(ValueError):
            train_toy_gan(steps=20)
        with self.assertRaises(ValueError):
            train_toy_gan(batch_size=4)


if __name__ == "__main__":
    unittest.main()
