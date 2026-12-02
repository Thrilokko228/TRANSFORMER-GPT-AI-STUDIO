import unittest

from transformer.gemini_agent import execute_allowed_tool, run_gemini_tool_agent


class GeminiAgentToolTests(unittest.TestCase):
    def test_calculator_tool_is_allowlisted_and_verified(self):
        result = execute_allowed_tool("Calculate a value", "calculator", {"expression": "8 * (3 + 2)"})
        self.assertEqual(result["tool_result"]["value"], 40.0)
        self.assertTrue(result["verified"])

    def test_text_inspector_tool(self):
        result = execute_allowed_tool("Inspect this text", "text_inspector", {"text": "AI learns. AI reasons."})
        self.assertEqual(result["tool_result"]["word_count"], 4)
        self.assertTrue(result["verified"])

    def test_knowledge_retriever_tool(self):
        result = execute_allowed_tool(
            "Find information about cats", "knowledge_retriever",
            {"documents": "Cats purr and sleep on blankets. Cars have engines and wheels.",
             "query": "cats purr"},
        )
        self.assertIn("[S1-C1]", result["tool_result"]["context"])
        self.assertTrue(result["verified"])

    def test_agent_validates_task_key_and_round_limit_before_provider_call(self):
        with self.assertRaises(ValueError):
            run_gemini_tool_agent("", "api-key")
        with self.assertRaises(ValueError):
            run_gemini_tool_agent("Explain attention", "")
        with self.assertRaises(ValueError):
            run_gemini_tool_agent("Explain attention", "api-key", max_tool_rounds=4)

    def test_rejects_unapproved_tools_and_bad_arguments(self):
        with self.assertRaises(ValueError):
            execute_allowed_tool("Do something", "shell", {"command": "whoami"})
        with self.assertRaises(ValueError):
            execute_allowed_tool("Calculate", "calculator", "2+2")


if __name__ == "__main__":
    unittest.main()
