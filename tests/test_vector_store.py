import unittest
import numpy as np

from transformer.vector_store import pack_vector, unpack_vector, rank_vector_rows


class PersistentVectorStoreTests(unittest.TestCase):
    def test_vector_blob_round_trip(self):
        values = np.linspace(-1, 1, 768, dtype=np.float32)
        restored = unpack_vector(pack_vector(values))
        np.testing.assert_allclose(restored, values, rtol=0, atol=0)
        self.assertEqual(len(pack_vector(values)), 768 * 4)

    def test_cosine_search_ranks_relevant_passage_first(self):
        first = np.zeros(768, dtype=np.float32)
        second = np.zeros(768, dtype=np.float32)
        first[0] = 1.0
        second[1] = 1.0
        rows = [
            ("S1-C1", 1, "relevant passage", pack_vector(first)),
            ("S2-C1", 2, "unrelated passage", pack_vector(second)),
        ]
        query = np.zeros(768, dtype=np.float32)
        query[0] = 1.0
        ranked = rank_vector_rows(rows, query, top_k=2)
        self.assertEqual(ranked[0]["id"], "S1-C1")
        self.assertGreater(ranked[0]["score"], ranked[1]["score"])

    def test_invalid_vector_shapes_and_zero_query_are_rejected(self):
        with self.assertRaises(ValueError):
            pack_vector([1.0, 2.0])
        rows = [("S1-C1", 1, "text", pack_vector(np.ones(768)))]
        with self.assertRaises(ValueError):
            rank_vector_rows(rows, np.zeros(768), top_k=1)


if __name__ == "__main__":
    unittest.main()
