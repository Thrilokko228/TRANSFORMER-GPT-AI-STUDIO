import unittest
import numpy as np

from transformer.tiny_gpt import train_tiny_gpt


class TinyGPTTests(unittest.TestCase):
    def test_trains_and_generates_with_learned_decoder_weights(self):
        corpus = "abcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabc"
        result = train_tiny_gpt(
            corpus, "abc", training_steps=160, context_length=8,
            dimension=8, hidden_size=16, max_new_tokens=12,
            temperature=0.7, top_k=3, seed=7
        )
        self.assertTrue(result["round_trip_prompt_preserved"])
        self.assertEqual(len(result["generated_text"]), len("abc") + 12)
        self.assertGreater(result["learned_parameters"], 0)
        self.assertEqual(result["architecture"].split(":")[0], "One-block decoder-only Transformer")
        self.assertTrue(np.isfinite(result["final_loss"]))
        self.assertLess(result["final_loss"], result["initial_loss"])
        self.assertGreater(len(result["loss_history"]), 1)

    def test_rejects_prompt_characters_outside_training_vocabulary(self):
        with self.assertRaises(ValueError):
            train_tiny_gpt("abcdefghijklmnopqrstuvwxyz " * 2, "😀", training_steps=20)

    def test_rejects_unsupported_training_size(self):
        with self.assertRaises(ValueError):
            train_tiny_gpt("abcabcabcabcabcabcabcabcabcabc", "abc", training_steps=10)


if __name__ == "__main__":
    unittest.main()
