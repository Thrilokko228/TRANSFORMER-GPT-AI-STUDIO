import unittest

from transformer.bpe import train_byte_bpe


class ByteLevelBPETests(unittest.TestCase):
    def test_bpe_round_trips_ascii_and_unicode(self):
        text = "banana bandana banana — café 😀"
        result = train_byte_bpe(text, vocab_size=300)
        self.assertEqual(result["decoded_text"], text)
        self.assertTrue(result["round_trip_exact"])
        self.assertGreater(result["vocabulary_size"], 256)
        self.assertGreater(result["merge_count"], 0)
        self.assertEqual(result["token_count"], len(result["tokens"]))

    def test_repeated_text_learns_compression_merges(self):
        result = train_byte_bpe("abababababababab", vocab_size=270)
        self.assertGreater(result["merge_count"], 0)
        self.assertLess(result["token_count"], result["original_byte_count"])

    def test_bpe_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            train_byte_bpe("")
        with self.assertRaises(ValueError):
            train_byte_bpe("text", vocab_size=256)
        with self.assertRaises(ValueError):
            train_byte_bpe("x" * 4001, vocab_size=300)


if __name__ == "__main__":
    unittest.main()
