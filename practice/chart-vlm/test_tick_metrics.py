"""Offline regression tests for chart-level joins and paired tick errors."""

import json
import unittest

from tick_metrics import compare, summarize


def scored(value, strict="correct", unit="u", raw="invalid_json"):
    return dict(answer=value, unit=unit, raw=raw, strict=strict)


class TickMetrics(unittest.TestCase):
    def setUp(self):
        self.cases, self.probes, self.before = {}, {}, {}
        for key in ("a", "b", "c"):
            labels = key == "c"
            metadata = dict(scene_id="second" if labels else "first", value_labels=labels, unit="u")
            self.cases[key] = dict(expected=7, **metadata)
            self.probes[key + "-high"] = dict(expected=43, **metadata)
            self.probes[key + "-low"] = dict(expected=36, **metadata)
            self.before.update({key: scored(7), key + "-high": scored(43), key + "-low": scored(36)})
        self.invalid = scored(None, "invalid_json", None)

    def test_direct_hit_and_pair_hit_can_be_disjoint(self):
        self.before["a"] = scored(10, "wrong_numeric")
        self.before["b-high"] = scored(42, "wrong_numeric")
        self.before["b-low"] = scored(35, "wrong_numeric")
        summary = summarize(self.before, self.cases, self.probes)
        axis = summary["axis"]
        self.assertEqual(axis["difference"]["strict_correct"], 1)
        self.assertEqual(axis["both_probes_correct"], 1)
        self.assertEqual(axis["all_three_correct"], 0)
        self.assertEqual(axis["read"]["abs_sum"], 2)
        self.assertEqual(summary["labelled"]["all_three_correct"], 1)
        self.assertEqual(summary["all"]["all_three_correct"], 1)

    def test_exclusions_keep_strict_denominator_and_separate_format_from_units(self):
        self.before["a-low"] = self.invalid
        self.before["a-high"] = scored(43, "wrong_unit", "other", "wrong_unit")
        self.before["b-low"] = scored(39, "wrong_numeric")
        stats = summarize(self.before, self.cases, self.probes)["axis"]["read"]
        self.assertEqual(stats, dict(total=4, strict_correct=1, raw_invalid=3, invalid=1,
                                     wrong_unit=1, valid=2, abs_sum=3, mae=1.5))

    def test_missing_error_is_not_zero(self):
        after = dict(self.before, c=self.invalid)
        stats = summarize(after, self.cases, self.probes)["labelled"]["difference"]
        self.assertEqual(stats["total"], 1)
        self.assertEqual(stats["valid"], 0)
        self.assertIsNone(stats["mae"])
        result = compare(self.before, after, self.cases, self.probes)
        delta = result["labelled"]["difference"]
        self.assertEqual(delta["common_valid"], 0)
        self.assertIsNone(delta["before_mae"])
        self.assertIsNone(delta["after_mae"])
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))

    def test_common_support_tracks_gains_and_losses_separately(self):
        self.before["a-low"] = self.invalid
        self.before["b-high"] = scored(53, "wrong_numeric")
        self.before["b-low"] = self.invalid
        after = self.before.copy()
        after["a-high"] = scored(43, "wrong_unit", "other")
        after["a-low"] = scored(36)
        after["b-high"] = scored(42, "wrong_numeric")
        delta = compare(self.before, after, self.cases, self.probes)["axis"]["read"]
        self.assertEqual(delta["common_valid"], 1)
        self.assertEqual((delta["before_mae"], delta["after_mae"]), (10, 1))
        self.assertEqual((delta["improved"], delta["worsened"], delta["unchanged"]), (1, 0, 0))
        self.assertEqual(delta["became_valid"], ["a-low"])
        self.assertEqual(delta["became_invalid"], ["a-high"])
        self.assertEqual(delta["both_invalid"], ["b-low"])
        self.assertEqual(delta["gains"], ["a-low"])
        self.assertEqual(delta["losses"], ["a-high"])

    def test_same_scene_can_gain_and_lose(self):
        self.before["a-high"] = scored(42, "wrong_numeric")
        after = self.before | {"a-high": scored(43), "b-low": scored(35, "wrong_numeric")}
        delta = compare(self.before, after, self.cases, self.probes)["axis"]
        for task in ("both_probes_correct", "all_three_correct"):
            self.assertEqual(delta[task], dict(gains=["a"], losses=["b"],
                                               gain_scenes=["first"], loss_scenes=["first"]))
        self.assertEqual(delta["read"]["worsened"], 1)
        self.assertEqual(delta["read"]["unchanged"], 2)

    def test_unpaired_or_surplus_outputs_fail(self):
        bad = self.before.copy()
        del bad["c-high"]
        with self.assertRaises(ValueError):
            compare(self.before, bad, self.cases, self.probes)
        with self.assertRaises(ValueError):
            summarize(self.before | {"extra": scored(7)}, self.cases, self.probes)
        with self.assertRaises(ValueError):
            summarize(bad, self.cases, {k: p for k, p in self.probes.items() if k != "c-high"})

    def test_wrong_scene_or_mislabeled_result_fails(self):
        with self.assertRaises(ValueError):
            summarize(dict(self.before, a=scored(True)), self.cases, self.probes)
        with self.assertRaises(ValueError):
            summarize(dict(self.before, a=scored(9)), self.cases, self.probes)
        self.probes["a-low"]["scene_id"] = "second"
        with self.assertRaises(ValueError):
            summarize(self.before, self.cases, self.probes)

    def test_free_control_reproduces_panel_and_missing_tape_reads(self):
        from prefix_metrics import evaluate
        from run_prefix_dev import FREE, references

        cases, probes, _ = references()
        runs = {name: evaluate(path, cases, probes)[0] for name, path in FREE.items()}
        for name, (correct, valid, error) in {
                "base": (7, 32, 37), "palette": (4, 29, 39), "distractor": (4, 29, 36)}.items():
            summary = summarize(runs[name], cases, probes)
            axis = summary["axis"]
            stats = axis["read"]
            self.assertEqual((stats["strict_correct"], stats["valid"], stats["abs_sum"]), (correct, valid, error))
            self.assertEqual(axis["difference"]["strict_correct"], 2)
            self.assertEqual(axis["both_probes_correct"], 0)
            self.assertEqual(summary["labelled"]["read"]["strict_correct"], 32)
            delta = compare(runs["base"], runs[name], cases, probes)["axis"]["read"]
            self.assertEqual(delta["common_valid"], valid)
            self.assertEqual(delta["became_invalid"], [] if name == "base" else [
                "point-dev-01-00-low", "point-dev-01-01-low", "point-dev-01-10-low"])


if __name__ == "__main__":
    unittest.main()
