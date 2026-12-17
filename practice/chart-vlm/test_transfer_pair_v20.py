"""Verify the gap-preserving amendment using only frozen templates and manifests."""
from pathlib import Path
import unittest

from transfer_pair_v20 import MANIFEST, read, reflected, templates, load, rank_order


class TransferTests(unittest.TestCase):
    def test_reflection(self):
        q = dict(triplet=[66,59,54])
        self.assertEqual(reflected(q)["triplet"], [66,61,54])
        self.assertEqual(reflected(reflected(q)),q)
        with self.assertRaises(ValueError):
            reflected(dict(triplet=[1,3,2]))

    def test_fallback(self):
        data = Path(__file__).parent/"results/2026-12-17/pair-v20/transfer/data"
        audit = load(data/"audit.json")
        self.assertEqual([int(k) for k,n in audit["original_translation_options"].items() if n==0],
                         audit["reflected"])
        self.assertEqual(audit["reflected"],[7,8])
        self.assertEqual(audit["training_cooccurrences"],0)
        before, after = templates(), read(data/MANIFEST)
        self.assertEqual(len(after),192)
        for q, y in zip(before, after, strict=True):
            for field in ("question","role","scene","value_labels","tick_step","chart_type"):
                self.assertEqual(q[field],y[field])
            self.assertEqual(rank_order(q), rank_order(y))
            if y["task"] == "difference":
                h,l = (y["values"][k] for k in y["indices"])
                self.assertEqual(y["expected"],h-l)
            else:
                self.assertEqual(y["expected"], y["triplet"]["hml".index(y["role"])])
        for i in range(0,192,6):
            def gaps(rows):
                return sorted(r["expected"] for r in rows[i:i+6] if r["task"]=="difference")
            self.assertEqual(gaps(before),gaps(after))


if __name__ == "__main__":
    unittest.main()
