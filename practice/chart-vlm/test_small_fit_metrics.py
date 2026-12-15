"""Synthetic answers on the frozen training cases. No model or images required."""
import json
import unittest

from build_offset import OUT, build, load_json
from small_fit_metrics import ARMS, SCENES, summarize


def answer(case, offset=0):
    return json.dumps(dict(answer=case["expected"] + offset, unit=case["unit"]))


class SmallFitMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pool = build(saved=load_json(OUT / "inputs.json"))[2]
        cls.cases = {k: v for k, v in pool.items() if v["task"] == "read" and v["scene_id"] in SCENES}
        cls.correct = {k: answer(c) for k, c in cls.cases.items()}

    def setUp(self):
        self.outputs = {arm: self.correct.copy() for arm in ARMS}
        self.outputs["base"] = {k: answer(c, 1) for k, c in self.cases.items()}

    def test_paired_counts_and_exact_change_are_separate(self):
        report, rows = summarize(self.cases, self.outputs)
        self.assertTrue(report["expand"])
        self.assertEqual(len(rows), 128)
        base, final = [report["arms"][a] for a in ("base", "e4")]
        self.assertEqual((base["pairs"]["same_wrong"], final["pairs"]["both"]), (32, 32))
        self.assertEqual(base["fit"]["target_moves"], dict(n=8, valid=8, both=0, exact_delta=8, unchanged=0))
        self.assertEqual(final["control"]["gained"], 32)
        self.assertEqual(final["scenes"][SCENES[0]], dict(n=4, fit=4, control=4, both=4))

    def test_earlier_pass_and_fit_gain_do_not_rescue_a_control_tie(self):
        for k, c in self.cases.items():
            if c["variant"].endswith("1"):
                self.outputs["e4"][k] = self.outputs["base"][k]
        report, _ = summarize(self.cases, self.outputs)
        self.assertFalse(report["expand"])
        self.assertFalse(report["checks"]["control"]["improved"])
        self.assertEqual(report["arms"]["e4"]["pairs"]["fit_only"], 32)

    def test_new_raw_failures_not_net_counts_and_no_format_penalty_after_parsing(self):
        a, b = "train-point-02-00-low", "train-point-02-00-high"
        self.outputs["base"][a] = "invalid"
        self.outputs["e4"][b] = "```json\n" + self.correct[b] + "\n```"
        report, _ = summarize(self.cases, self.outputs)
        self.assertFalse(report["expand"])
        item = report["arms"]["e4"]["fit"]
        self.assertEqual((item["raw_invalid"], item["new_raw_invalid"], item["new_formatted_invalid"]), (1, 1, 0))
        self.assertEqual((item["raw_correct"], item["correct"]), (31, 32))

    def test_invalid_replies_do_not_count_as_stable_or_valid_motion(self):
        self.outputs["e4"] = {k: "null" for k in self.cases}
        a, b = "train-point-02-00-high", "train-point-02-01-high"
        self.outputs["e4"][a] = json.dumps(dict(answer=self.cases[a]["expected"], unit="other"))
        self.outputs["e4"][b] = '{"answer":1,"answer":2,"unit":"other"}'
        report, _ = summarize(self.cases, self.outputs)
        final = report["arms"]["e4"]
        self.assertFalse(report["expand"])
        self.assertEqual(final["pairs"]["invalid_neither"], 32)
        self.assertEqual(final["pairs"]["stable"], 0)
        self.assertEqual(final["control"]["target_moves"]["valid"], 0)
        self.assertEqual(final["fit"]["new_formatted_invalid"], 32)
        self.assertIsNone(final["fit"]["mae"])

    def test_question_memory_has_no_motion(self):
        for k in self.cases:
            original = k.replace("-10-", "-00-").replace("-11-", "-01-")
            self.outputs["e4"][k] = self.correct[original]
        report, _ = summarize(self.cases, self.outputs)
        for side in ("fit", "control"):
            data = report["arms"]["e4"][side]
            self.assertEqual(data["correct"], 24)
            self.assertEqual(data["target_moves"], dict(n=8, valid=8, both=0, exact_delta=0, unchanged=8))

    def test_mismatched_cases_or_output_ids_fail(self):
        key = "train-point-02-01-high"
        broken = dict(self.cases)
        broken[key] = dict(broken[key], question="other")
        with self.assertRaises(ValueError):
            summarize(broken, self.outputs)
        del broken[key]
        with self.assertRaises(ValueError):
            summarize(broken, self.outputs)
        del self.outputs["e1"][key]
        with self.assertRaises(ValueError):
            summarize(self.cases, self.outputs)
        del self.outputs["e1"]
        with self.assertRaises(ValueError):
            summarize(self.cases, self.outputs)


if __name__ == "__main__":
    unittest.main()
