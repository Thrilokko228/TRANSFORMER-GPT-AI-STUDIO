import unittest

from transformer.rag_evaluation import evaluate_retrieval


class RAGEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.documents = (
            "Cats are companion animals. Cats purr and sleep on blankets.\n"
            "Cars use engines and wheels for road travel.\n"
            "Dogs are loyal companion animals and enjoy walks."
        )

    def test_returns_precision_recall_and_reciprocal_rank(self):
        result = evaluate_retrieval(
            self.documents, "cats purr companion", relevant_sources=[1], chunk_size=20, top_k=3
        )
        self.assertEqual(result["ranked_source_ids"][0], 1)
        self.assertAlmostEqual(result["metrics"]["precision_at_k"], 1 / 3, places=5)
        self.assertEqual(result["metrics"]["recall_at_k"], 1.0)
        self.assertEqual(result["metrics"]["mean_reciprocal_rank"], 1.0)
        self.assertEqual(result["metrics"]["hit_rate_at_k"], 1)

    def test_no_relevant_hit_has_zero_recall_and_mrr(self):
        result = evaluate_retrieval(
            self.documents, "cats purr companion", relevant_sources=[2], chunk_size=20, top_k=1
        )
        self.assertEqual(result["metrics"]["recall_at_k"], 0)
        self.assertEqual(result["metrics"]["mean_reciprocal_rank"], 0)
        self.assertEqual(result["metrics"]["hit_rate_at_k"], 0)

    def test_validates_relevance_labels_and_k(self):
        for labels in ([], [0], [-1], [True], ["1"]):
            with self.subTest(labels=labels):
                with self.assertRaises(ValueError):
                    evaluate_retrieval(self.documents, "cats", labels)
        with self.assertRaises(ValueError):
            evaluate_retrieval(self.documents, "cats", [1], top_k=6)


if __name__ == "__main__":
    unittest.main()
