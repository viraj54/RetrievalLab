
import unittest

from evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    hit_rate_at_k,
    reciprocal_rank,
    ndcg_at_k,
    evaluate_retrieval
)


class TestRetrievalMetrics(unittest.TestCase):

    def setUp(self):
        self.retrieved = [24, 21, 22, 15, 16]
        self.relevant = [21, 22]

    def test_precision_at_5(self):
        self.assertAlmostEqual(
            precision_at_k(self.retrieved, self.relevant, 5),
            0.4
        )

    def test_recall_at_5(self):
        self.assertAlmostEqual(
            recall_at_k(self.retrieved, self.relevant, 5),
            1.0
        )

    def test_hit_rate_at_5(self):
        self.assertEqual(
            hit_rate_at_k(self.retrieved, self.relevant, 5),
            1
        )

    def test_hit_rate_when_no_relevant_chunk(self):
        self.assertEqual(
            hit_rate_at_k([1, 2, 3], [21, 22], 3),
            0
        )

    def test_reciprocal_rank(self):
        self.assertAlmostEqual(
            reciprocal_rank(self.retrieved, self.relevant),
            0.5
        )

    def test_ndcg_at_5(self):
        # Relevant chunks occur at ranks 2 and 3.
        self.assertAlmostEqual(
            ndcg_at_k(self.retrieved, self.relevant, 5),
            0.693426
        , places=5)

    def test_evaluate_retrieval(self):
        results = evaluate_retrieval(
            self.retrieved,
            self.relevant,
            k_values=(1, 3, 5)
        )

        self.assertIn("Precision@5", results)
        self.assertIn("Recall@5", results)
        self.assertIn("HitRate@5", results)
        self.assertIn("nDCG@5", results)
        self.assertIn("MRR", results)


if __name__ == "__main__":
    unittest.main()
