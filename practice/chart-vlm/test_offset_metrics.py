"""Tests for matched denominators, signed changes and immutable evidence."""
from copy import deepcopy
import unittest

from build_offset import OUT, load_json
from offset_fit import changes, fixtures
from offset_norms import summarize
from offset_panels import ARMS
from score_offset import compare_probes, observe, round_stats, score


def item(x, y):
    status = "invalid_json" if y is None else "correct" if y == x else "wrong_numeric"
    return dict(expected=x, unit="u", value_labels=False, outputs={
        name: dict(answer=y, strict=status, unit="u") for name in ARMS})


class OffsetMetrics(unittest.TestCase):
    def test_nearest_is_a_subset(self):
        records = [item(12, 10), item(12, 15), item(14, 14), item(15, 15), item(13, None)]
        r = round_stats(records, "base")
        self.assertEqual([r[k] for k in ("n", "valid", "invalid", "exact", "off_total", "off_valid")],
                         [5, 4, 1, 2, 4, 3])
        self.assertEqual((r["to_multiple_five"], r["to_nearest_five"], r["to_multiple_ten"]), (2, 1, 1))
        self.assertEqual((r["signed_sum"], r["sum_abs"], r["mae"]), (1, 5, 1.25))

    def test_common_requires_all_three(self):
        a, b = item(42, 42), item(51, 50)
        a["outputs"]["unit"]["unit"] = "other"
        self.assertIsNone(observe(a, "unit"))
        self.assertEqual(compare_probes([a])["common_valid"]["offset"]["mae"], None)
        common = compare_probes([a, b])["common_valid"]
        self.assertEqual([common[k]["n"] for k in ARMS], [1, 1, 1])
        self.assertEqual([common[k]["mae"] for k in ARMS], [1, 1, 1])

    def test_invalid_answers_are_not_stable(self):
        a = changes(51, 47, None, None)
        self.assertFalse(any(a.values()))
        b = changes(51, 47, 50, 46)
        self.assertTrue(b["tracks"] and b["aligned"])
        self.assertFalse(b["both"])
        self.assertFalse(changes(51, 47, 50, 54)["aligned"])

    def test_fit_is_training_only(self):
        questions, manifest = fixtures(OUT)
        self.assertEqual(len(questions), 48)
        for old, new in questions.values():
            self.assertEqual(old["split"], "train")
            self.assertEqual(new["split"], "train")
            self.assertEqual(old["question"], new["question"])
            self.assertNotEqual(old["expected"], new["expected"])
        self.assertEqual(len(manifest), 96)
        self.assertTrue(all(set(r) == {"case_id", "question", "image_path", "image_sha256"} for r in manifest))

    def test_projection_coverage(self):
        values = load_json(OUT / "update-norms.json")
        run = load_json(OUT / "train/offset/train-receipt.json")
        stats = summarize(values, run)
        self.assertEqual(stats["changed"], 112)
        self.assertGreater(stats["distance_over_old_norm"], 0)
        bad = deepcopy(values)
        bad["projections"][0] = bad["projections"][1]
        with self.assertRaises(ValueError):
            summarize(bad, run)
        bad = deepcopy(values)
        bad["projections"][0]["cross"] = float("nan")
        with self.assertRaises(ValueError):
            summarize(bad, run)

    def test_archived_study(self):
        s = score(OUT, True)
        self.assertEqual((s["dev_passed"], s["repeat"]["equal"]), (5, 48))
        self.assertEqual(s["anchor_matches_per_arm"], 48)
        self.assertFalse(s["eligible"])
        self.assertFalse(s["fit_used_for_selection"])
        micro = s["micro"]["offset"]["axis"]
        self.assertEqual((micro["probe_correct"], micro["both_probes_correct"], micro["direct_correct"]),
                         (14, 3, 2))
        self.assertEqual((micro["reads"]["valid"], micro["reads"]["invalid_count"]), (45, 3))


if __name__ == "__main__":
    unittest.main()
