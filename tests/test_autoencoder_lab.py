import unittest

from transformer.autoencoder_lab import train_tiny_autoencoder


class TinyAutoencoderTests(unittest.TestCase):
    def setUp(self):
        self.samples = (
            [[0, 0, 0, 0], [0, 1, 0, 1], [1, 0, 1, 0], [1, 1, 1, 1]] * 4
        )

    def test_autoencoder_learns_compact_reconstruction(self):
        result = train_tiny_autoencoder(self.samples, epochs=5000, learning_rate=1.0, latent_size=2)
        self.assertLess(result["final_mse"], result["initial_mse"])
        self.assertLess(result["final_mse"], 0.01)
        self.assertEqual(len(result["latent_vectors"]), len(self.samples))
        self.assertEqual(len(result["reconstructions"][0]), 4)
        self.assertEqual(result["latent_size"], 2)

    def test_rejects_wrong_shape_and_invalid_values(self):
        with self.assertRaises(ValueError):
            train_tiny_autoencoder([[0, 1], [1, 0], [0, 0], [1, 1]])
        invalid = [[0, 0, 0, 0], [0, 1, 0, 1], [1, 0, 1, 0], [1, 1, 1, 2]]
        with self.assertRaises(ValueError):
            train_tiny_autoencoder(invalid)

    def test_rejects_invalid_hyperparameters(self):
        with self.assertRaises(ValueError):
            train_tiny_autoencoder(self.samples, epochs=10)
        with self.assertRaises(ValueError):
            train_tiny_autoencoder(self.samples, latent_size=4)


if __name__ == "__main__":
    unittest.main()
