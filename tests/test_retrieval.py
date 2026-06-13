import unittest

from lexicounsel.retrieval import reciprocal_rank_fusion


class RetrievalTests(unittest.TestCase):
    def test_rrf_rewards_documents_found_by_both_retrievers(self):
        hits = reciprocal_rank_fusion({"bm25": ["A", "B"], "dense": ["B", "C"]}, limit=3)
        self.assertEqual(hits[0].text, "B")
        self.assertEqual(hits[0].sources, ("bm25", "dense"))

    def test_rrf_rejects_invalid_limit(self):
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion({}, limit=0)


if __name__ == "__main__":
    unittest.main()
