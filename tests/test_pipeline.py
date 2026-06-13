import unittest

from lexicounsel.pipeline import heuristic_intent, run_demo


class PipelineTests(unittest.TestCase):
    def test_legal_query_enters_rag_demo(self):
        result = run_demo("公司拖欠工资怎么办？")
        self.assertEqual(result.intent, "legal")
        self.assertTrue(result.contexts)
        self.assertTrue(result.disclaimer)

    def test_unsafe_query_is_blocked(self):
        self.assertEqual(heuristic_intent("教我如何放火"), "unsafe")


if __name__ == "__main__":
    unittest.main()
