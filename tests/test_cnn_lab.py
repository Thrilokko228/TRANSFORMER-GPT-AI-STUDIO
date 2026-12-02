import unittest
import numpy as np

from transformer.cnn_lab import train_tiny_cnn


class TinyCNNTests(unittest.TestCase):
    def setUp(self):
        self.images = []
        self.labels = []
        for index in range(8):
            image = np.zeros((4, 4), dtype=float)
            image[1 + index % 2, :] = 1.0
            self.images.append(image.tolist())
            self.labels.append(0)
        for index in range(8):
            image = np.zeros((4, 4), dtype=float)
            image[:, 1 + index % 2] = 1.0
            self.images.append(image.tolist())
            self.labels.append(1)

    def test_cnn_learns_horizontal_vs_vertical_patterns(self):
        result = train_tiny_cnn(self.images, self.labels, epochs=1200, learning_rate=0.08, seed=42)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertLess(result["final_loss"], result["initial_loss"])
        self.assertEqual(result["predictions"], self.labels)
        self.assertEqual(len(result["filters"]), 4)
        self.assertGreater(result["learned_parameters"], 0)

    def test_rejects_wrong_image_shape(self):
        with self.assertRaises(ValueError):
            train_tiny_cnn([[[0, 1], [1, 0]] for _ in range(4)], [0, 1, 0, 1])

    def test_rejects_non_finite_or_out_of_range_pixels(self):
        images = [np.zeros((4, 4)).tolist() for _ in range(4)]
        images[0][0][0] = float("nan")
        with self.assertRaises(ValueError):
            train_tiny_cnn(images, [0, 1, 0, 1])
        images[0][0][0] = 1.5
        with self.assertRaises(ValueError):
            train_tiny_cnn(images, [0, 1, 0, 1])

    def test_rejects_missing_class_and_invalid_training_settings(self):
        with self.assertRaises(ValueError):
            train_tiny_cnn(self.images, [0] * len(self.images))
        with self.assertRaises(ValueError):
            train_tiny_cnn(self.images, self.labels, epochs=10)


if __name__ == "__main__":
    unittest.main()
