import unittest

from transformer.gru_lab import train_tiny_gru


class TinyGRUTests(unittest.TestCase):
    def setUp(self):
        self.sequences = [[[(index >> step) & 1] for step in range(4)] for index in range(16)]
        self.labels = [1 if index else 0 for index in range(16)]

    def test_gru_learns_sequence_contains_signal_task(self):
        result = train_tiny_gru(
            self.sequences, self.labels, epochs=3000, learning_rate=0.08, hidden_size=8, seed=42
        )
        self.assertGreaterEqual(result["accuracy"], 0.9)
        self.assertLess(result["final_loss"], result["initial_loss"])
        self.assertEqual(len(result["predictions"]), len(self.labels))
        self.assertEqual(set(result["gate_means"]), {"update", "reset"})
        self.assertGreater(result["learned_parameters"], 0)

    def test_rejects_invalid_shapes_values_and_single_class(self):
        with self.assertRaises(ValueError):
            train_tiny_gru([[[0]], [[1]], [[0]], [[1]]], [0, 1, 0, 1])
        bad = [[[(i >> step) & 1] for step in range(4)] for i in range(4)]
        bad[0][0][0] = 2
        with self.assertRaises(ValueError):
            train_tiny_gru(bad, [0, 1, 0, 1])
        with self.assertRaises(ValueError):
            train_tiny_gru(self.sequences, [0] * 16)


if __name__ == "__main__":
    unittest.main()
