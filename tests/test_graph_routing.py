import unittest

from self_healing_rag.graph import route_after_context_grade, route_after_critique


class GraphRoutingTests(unittest.TestCase):
    def test_nonempty_but_rejected_context_retries_retrieval(self):
        state = {
            "retrieved_docs": [{"content": "weak match", "source": "a.md", "score": 0.01}],
            "context_approved": False,
            "retrieval_attempts": 1,
            "generation_attempts": 0,
            "max_retrieval_attempts": 2,
            "max_attempts": 3,
        }
        self.assertEqual(route_after_context_grade(state), "rewrite_query")

    def test_approved_context_proceeds_to_generation(self):
        self.assertEqual(
            route_after_context_grade({"context_approved": True}),
            "generate_answer",
        )

    def test_context_retry_budget_exhaustion_falls_back(self):
        state = {
            "context_approved": False,
            "retrieval_attempts": 2,
            "generation_attempts": 0,
            "max_retrieval_attempts": 2,
            "max_attempts": 3,
        }
        self.assertEqual(route_after_context_grade(state), "fallback_answer")

    def test_total_retry_budget_is_enforced_after_critique(self):
        state = {
            "critique": {
                "approved": False,
                "retry_type": "regenerate",
                "reason": "unsupported",
                "feedback": "try again",
            },
            "retrieval_attempts": 1,
            "generation_attempts": 2,
            "max_retrieval_attempts": 3,
            "max_generation_attempts": 3,
            "max_attempts": 3,
        }
        self.assertEqual(route_after_critique(state), "fallback_answer")


if __name__ == "__main__":
    unittest.main()
