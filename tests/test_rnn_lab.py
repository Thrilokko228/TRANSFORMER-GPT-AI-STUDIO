import unittest

from transformer.rnn_lab import train_tiny_rnn


class TinyRNNTests(unittest.TestCase):
    def setUp(self):
        self.sequences = [[[(index >> step) & 1] for step in range(4)] for index in range(16)]
        self.labels = [1 if index else 0 for index in range(16)]

    def test_rnn_learns_sequence_contains_signal_task(self):
        result = train_tiny_rnn(
            self.sequences, self.labels, epochs=4000, learning_rate=0.1, hidden_size=8, seed=42
        )
        self.assertEqual(result["accuracy"], 1.0)
        self.assertLess(result["final_loss"], result["initial_loss"])
        self.assertEqual(result["predictions"], self.labels)
        self.assertGreater(result["learned_parameters"], 0)

    def test_rejects_invalid_sequence_shapes_and_values(self):
        with self.assertRaises(ValueError):
            train_tiny_rnn([[[0], [1]], [[1], [0]], [[0], [0]], [[1], [1]]], [0, 1, 0, 1])
        bad = [[[(i >> step) & 1] for step in range(4)] for i in range(4)]
        bad[0][0][0] = 2
        with self.assertRaises(ValueError):
            train_tiny_rnn(bad, [0, 1, 0, 1])

    def test_rejects_single_class_and_invalid_epochs(self):
        with self.assertRaises(ValueError):
            train_tiny_rnn(self.sequences, [0] * 16)
        with self.assertRaises(ValueError):
            train_tiny_rnn(self.sequences, self.labels, epochs=10)


if __name__ == "__main__":
    unittest.main()
