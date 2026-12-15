"""Regression tests for restored charts, one-unit training and paired measurement."""

from collections import Counter
from copy import deepcopy
import json
import unittest

from audit_unit_pixels import check_evidence
from build_unit_shift import build, ROOT
from score_unit_shift import evaluate, improved_tracking, load_json, NAMES, prepare, training
from train_unit_shift import audit
from unit_shift_metrics import validate


class ShiftResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref, cls.pf, cls.cases, cls.digest = prepare()
        cls.inputs = load_json(ROOT / "inputs.json")

    def test_training_counterpart(self):
        stats, _ = training(ROOT, True)
        self.assertEqual((stats["changed_images"], stats["changed_answers"]), (32, 64))
        self.assertEqual((stats["space_tokens"], stats["unit_tokens"]), (2310, 2294))
        self.assertEqual([stats[k]["one_digit"] for k in ("space", "unit")], [22, 42])
        run = load_json(ROOT / "train/unit/train-receipt.json")
        run["step_logs"][0]["supervised_tokens"] -= 1
        with self.assertRaisesRegex(ValueError, "changed mask"):
            audit(run, self.pf, self.cases["train"], self.digest)

    def test_development_shifts(self):
        main = {k: r for k, r in self.cases["micro"].items() if r["task"] == "difference"}
        self.assertEqual(len(validate(main)), 8)
        for split, counts in (("train", [32, 8, 8, 4, 12]), ("micro", [16, 2, 14, 2, 14])):
            images = self.inputs[split]["images"]
            histogram = Counter(abs(v["dy"]) for v in images.values())
            self.assertEqual([histogram[i] for i in range(5)], counts)
        for k, row in main.items():
            if row["variant"][0] == "0":
                continue
            other = self.inputs["micro"]["images"][k[:-2] + "0" + k[-1]]
            this = self.inputs["micro"]["images"][k]
            moved = [i for i, (x, y) in enumerate(zip(other["y"], this["y"], strict=True)) if x != y]
            self.assertEqual(moved, [this["target"]])
            self.assertEqual(row["position"], this["position"])

    def test_reject_changed_pixel_or_pair(self):
        altered = deepcopy(self.inputs)
        altered["micro"]["images"]["unit-dev-01-10"]["dy"] = 0
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            build(receipt=altered)
        pixels = load_json(ROOT / "pixels.json")
        check_evidence(pixels, self.cases["micro"])
        pixels["pairs"][0]["changed_rows"] = 0
        with self.assertRaisesRegex(ValueError, "processor difference"):
            check_evidence(pixels, self.cases["micro"])

    def test_tracking_requires_two_strict_gains_and_no_stability_loss(self):
        group = dict(target=dict(all_deltas_correct=3, both_strict=1), distractor=dict(all_deltas_correct=10))
        sample = {name: dict(axis=deepcopy(group)) for name in NAMES}
        trial = sample["unit"]["axis"]
        self.assertFalse(improved_tracking(sample))
        trial["target"]["all_deltas_correct"] = 5
        self.assertFalse(improved_tracking(sample))
        trial["target"]["both_strict"] = 2
        self.assertTrue(improved_tracking(sample))
        trial["distractor"]["all_deltas_correct"] = 9
        self.assertFalse(improved_tracking(sample))

    def test_entire_replay(self):
        files = evaluate(ROOT, True)
        for name, data in files.items():
            self.assertEqual((ROOT / "scores" / name).read_bytes(), data)
        selection = json.loads(files["selection.json"])
        self.assertIsNone(selection["selected"])
        self.assertEqual(sum(v["passed"] for v in selection["checks"]["unit"]["changes"].values()), 5)
        self.assertEqual(selection["dev"]["unit_vs"]["space"]["changed_main"], [])
        self.assertEqual(selection["dev"]["unit_vs"]["space"]["changed_probes"], [])
        self.assertFalse(selection["points"]["joint_axis_gain"])
        self.assertEqual(selection["points"]["runs"]["unit"]["questions"]["axis"]["probe_correct"], 5)
        micro = json.loads(files["micro.json"])
        self.assertEqual(micro["anchor_matches"], dict.fromkeys(NAMES, 48))
        for model in NAMES:
            rows = [json.loads(line) for line in files[model + "-pairs.jsonl"].splitlines()]
            self.assertEqual(len(rows), 56)
            for group, flag in (("axis", False), ("labelled", True)):
                for kind in ("target", "distractor"):
                    items = [r for r in rows if r["value_labels"] is flag and
                             (r["kind"] == "distractor") == (kind == "distractor")]
                    counts = [len(items), sum(e["all_deltas_correct"] for e in items),
                              sum(e["both_strict"] for e in items)]
                    self.assertEqual(micro["paired"][model][group][kind], counts)


if __name__ == "__main__":
    unittest.main()
