"""Replay checks on synthetic products. No adapters, torch or GPU required."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mirror_norms as norms


class MirrorNorms(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        receipt = self.root / norms.RECEIPT
        receipt.parent.mkdir()
        receipt.write_bytes((norms.SOURCE / norms.RECEIPT).read_bytes())
        self.data = dict(sources=norms.provenance(self.root), products={
            epoch: {p: [[4, 9, 6, 1] for _ in range(28)] for p in norms.PROJECTIONS}
            for epoch in norms.STEPS})

    def test_aggregate_concatenates_before_normalization(self):
        # (3,0) vs (0,4), concatenated with identical 1s.
        data = norms.aggregate([[9, 16, 0, 25], [1, 1, 1, 0]])
        self.assertEqual(data["changed"], 1)
        self.assertEqual(data["distance"], 5)
        self.assertAlmostEqual(data["cosine"], 1 / math.sqrt(170))
        self.assertAlmostEqual(data["distance_over_old_norm"], 5 / math.sqrt(10))

    def test_audit_and_provenance(self):
        path = self.root / norms.FILE
        path.write_text(json.dumps(self.data), encoding="utf8")
        result = norms.audit(self.root)
        self.assertEqual(result["e4"]["all"]["projections"], 112)
        self.assertEqual(result["e1"]["k_proj"]["changed"], 28)
        self.assertEqual(result["e2"]["v_proj"]["distance_over_old_norm"], 0.5)
        self.data["sources"]["runs"]["mirror"]["checkpoints"]["e1"]["parameter_sha256"] = "0" * 64
        path.write_text(json.dumps(self.data), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "provenance"):
            norms.audit(self.root)

    def test_invalid_dot_products_and_distances(self):
        for row in ([1, 1, 2, 1], [1, 1, -2, 6], [1, 1, 0, 3], [4, 9, math.nan, 1],
                    [1, 1, 0, math.inf], [0, 1, 0, 1], [1, 1, 1, -1]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                norms.aggregate([row])

    def test_incomplete_coverage(self):
        self.data["products"]["e4"]["o_proj"].pop()
        with self.assertRaisesRegex(ValueError, "projection"):
            norms.summarize(self.data, self.root)
        del self.data["products"]["e4"]
        with self.assertRaisesRegex(ValueError, "epoch"):
            norms.summarize(self.data, self.root)


if __name__ == "__main__":
    unittest.main()
