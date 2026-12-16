"""Synthetic invariants for the v6 transfer diagnostic. No GPU or renderer needed."""

import hashlib
import unittest

from build_transfer_v6 import design, verify


class TransferChecks(unittest.TestCase):
    def setUp(self):
        self.main, self.probes = design()
        for case in self.main + self.probes:
            case["image_sha256"] = hashlib.sha256(case["image_path"].encode()).hexdigest()

    def test_balanced_and_disjoint(self):
        audit = verify(self.main, self.probes)
        self.assertEqual(audit["gap_counts"], {"short": 8, "equal": 8, "long": 8})
        self.assertEqual(audit["novel_source_pairs"], 12)
        self.assertEqual(audit["novel_chart_orders"], 12)
        rows = self.main + self.probes
        self.assertEqual(len({r["case_id"] for r in rows}), 72)

    def test_annotation_is_the_only_intervention(self):
        for left, right in zip(self.main[::2], self.main[1::2], strict=True):
            self.assertFalse(left["value_labels"])
            self.assertTrue(right["value_labels"])
            for key in ("pair_id", "chart_type", "source_group", "tick_step", "gap_kind", "question",
                        "values", "color", "indices", "operands", "operand_labels", "expected", "unit"):
                self.assertEqual(left[key], right[key], key)

    def test_probe_and_difference_targets(self):
        for i, case in enumerate(self.main):
            high, low = self.probes[2*i:2*i+2]
            self.assertEqual(high["expected"] - low["expected"], case["expected"])
            for probe, role, index, label in zip((high, low), ("high", "low"), case["indices"],
                                                 case["operand_labels"], strict=True):
                self.assertEqual(probe["case_id"], case["case_id"] + "-" + role)
                self.assertEqual(probe["expected"], case["values"][index])
                self.assertEqual(probe["read_label"], label)
                self.assertEqual(probe["unit"], case["unit"])
                self.assertEqual(probe["image_sha256"], case["image_sha256"])

    def test_rejects_changed_probe(self):
        self.probes[-1]["expected"] += 1
        with self.assertRaisesRegex(ValueError, "input drift"):
            verify(self.main, self.probes)

    def test_rejects_reused_image(self):
        self.main[1]["image_sha256"] = self.main[0]["image_sha256"]
        with self.assertRaisesRegex(ValueError, "image digests"):
            verify(self.main, self.probes)

    def test_rejects_changed_question(self):
        self.main[0]["question"] = self.main[2]["question"]
        with self.assertRaisesRegex(ValueError, "input drift"):
            verify(self.main, self.probes)


if __name__ == "__main__":
    unittest.main()
