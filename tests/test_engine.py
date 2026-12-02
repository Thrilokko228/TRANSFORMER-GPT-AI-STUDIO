import unittest
import numpy as np

from transformer.engine import (
    tokenize_text, stable_softmax, causal_mask,
    sinusoidal_positions, build_attention_demo, math_calculation, fit_linear_regression, train_xor_network, build_ppmi_embeddings, generate_bigram_text, retrieve_rag_context, run_safe_agent, _safe_numeric_expression, kmeans_clustering, fit_logistic_regression,
)


class TransformerEngineTests(unittest.TestCase):
    def test_tokenizer_returns_ids(self):
        result = tokenize_text("Hello, hello!")
        self.assertEqual(result["tokens"], ["Hello", ",", "hello", "!"])
        self.assertEqual(result["token_ids"], [0, 1, 2, 3])

    def test_softmax_sums_to_one(self):
        result = stable_softmax([2.0, 1.0, 0.0])
        self.assertAlmostEqual(float(np.sum(result)), 1.0)

    def test_causal_mask_blocks_future(self):
        mask = np.asarray(causal_mask(4))
        self.assertEqual(mask.tolist(), [[1,0,0,0],[1,1,0,0],[1,1,1,0],[1,1,1,1]])

    def test_sinusoidal_shape(self):
        result = sinusoidal_positions(3, 6)
        self.assertEqual(np.asarray(result).shape, (3, 6))

    def test_attention_rows_sum_to_one(self):
        result = build_attention_demo(["one", "two", "three"], causal=True)
        weights = np.asarray(result["attention_matrix"])
        np.testing.assert_allclose(weights.sum(axis=1), np.ones(3), atol=1e-4)
        self.assertEqual(weights[0, 1], 0.0)
        self.assertEqual(weights[0, 2], 0.0)

    def test_linear_regression_recovers_line(self):
        result = fit_linear_regression([1, 2, 3, 4], [3, 5, 7, 9])
        self.assertAlmostEqual(result["slope"], 2.0)
        self.assertAlmostEqual(result["intercept"], 1.0)
        self.assertAlmostEqual(result["metrics"]["mse"], 0.0)
        self.assertAlmostEqual(result["metrics"]["r2"], 1.0)

    def test_linear_regression_rejects_constant_x(self):
        with self.assertRaises(ValueError):
            fit_linear_regression([2, 2, 2], [1, 2, 3])

    def test_logistic_regression_learns_separable_classes(self):
        features = [[0, 0], [0, 1], [1, 0], [1, 1], [2, 1], [1, 2], [3, 3], [3, 4]]
        labels = [0, 0, 0, 0, 1, 1, 1, 1]
        result = fit_logistic_regression(features, labels, epochs=3000, learning_rate=0.3)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["predictions"], labels)
        self.assertLess(result["final_loss"], 0.1)

    def test_logistic_regression_rejects_single_class(self):
        with self.assertRaises(ValueError):
            fit_logistic_regression([[0, 0], [0, 1], [1, 0], [1, 1]], [1, 1, 1, 1])

    def test_kmeans_finds_two_separated_clusters(self):
        points = [[0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [11, 10]]
        result = kmeans_clustering(points, k=2, max_iterations=50, seed=42)
        self.assertEqual(len(result["centroids"]), 2)
        self.assertEqual(len(result["labels"]), 6)
        centers = sorted(result["centroids"], key=lambda point: point[0])
        self.assertLess(centers[0][0], 2)
        self.assertGreater(centers[1][0], 9)
        self.assertGreaterEqual(result["inertia"], 0)

    def test_kmeans_rejects_non_2d_points(self):
        with self.assertRaises(ValueError):
            kmeans_clustering([[1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6]], 2)

    def test_safe_agent_calculator_and_verification(self):
        result = run_safe_agent("Calculate this", "calculator", expression="2 + 3 * 4")
        self.assertEqual(result["tool_result"]["value"], 14.0)
        self.assertTrue(result["verified"])
        self.assertEqual(result["selected_tool"], "calculator")

    def test_safe_calculator_rejects_code_execution(self):
        with self.assertRaises(ValueError):
            _safe_numeric_expression("__import__('os').system('whoami')")

    def test_agent_auto_selects_text_inspector(self):
        result = run_safe_agent("Inspect this sentence", "auto", text="AI learns from data. AI can generalize.")
        self.assertEqual(result["selected_tool"], "text_inspector")
        self.assertEqual(result["tool_result"]["word_count"], 7)

    def test_rag_retrieval_ranks_relevant_document(self):
        docs = "Cats are small pets that purr and sleep on warm blankets.\nCars have engines, wheels and brakes for road travel."
        result = retrieve_rag_context(docs, "cats purr pets", chunk_size=20, top_k=2)
        self.assertEqual(result["results"][0]["source"], 1)
        self.assertGreater(result["results"][0]["score"], 0)
        self.assertIn("[S1-C1]", result["context"])

    def test_rag_retrieval_rejects_empty_query(self):
        with self.assertRaises(ValueError):
            retrieve_rag_context("A useful paragraph with enough words for the corpus.", " ")

    def test_bigram_generator_is_reproducible(self):
        corpus = "the cat sat on the mat the cat ate fish the dog sat on the rug the dog ate food"
        result = generate_bigram_text(corpus, "the cat", max_tokens=12, seed=9)
        again = generate_bigram_text(corpus, "the cat", max_tokens=12, seed=9)
        self.assertEqual(result["generated_tokens"], again["generated_tokens"])
        self.assertEqual(len(result["steps"]), 12)
        self.assertTrue(result["generated_text"].startswith("the cat"))

    def test_bigram_generator_rejects_unknown_prompt(self):
        with self.assertRaises(ValueError):
            generate_bigram_text("the cat sat on the mat the dog sat", "unknown")

    def test_ppmi_embeddings_return_vectors_and_neighbors(self):
        result = build_ppmi_embeddings("cat likes milk cat likes fish dog likes milk dog likes fish", 2, 4, "cat")
        self.assertIn("cat", result["words"])
        self.assertEqual(len(result["embeddings"]), len(result["words"]))
        self.assertEqual(len(result["embeddings"][0]), 4)
        self.assertTrue(result["nearest_neighbors"])
        matrix = np.asarray(result["similarity_matrix"])
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-4)

    def test_ppmi_embeddings_reject_too_short_corpus(self):
        with self.assertRaises(ValueError):
            build_ppmi_embeddings("one two")

    def test_xor_network_learns_xor(self):
        result = train_xor_network(epochs=3000, learning_rate=0.8)
        self.assertLess(result["final_loss"], result["initial_loss"])
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual([row["prediction"] for row in result["samples"]], [0, 1, 1, 0])

    def test_xor_network_rejects_invalid_epochs(self):
        with self.assertRaises(ValueError):
            train_xor_network(epochs=10)

    def test_cosine_similarity(self):
        result = math_calculation("cosine", [1, 0], [1, 0])
        self.assertAlmostEqual(result["result"], 1.0)


if __name__ == "__main__":
    unittest.main()
