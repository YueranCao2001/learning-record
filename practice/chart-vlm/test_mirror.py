"""Counterexamples for the physical-side convention and matched-steps audit."""
import json
import tempfile
import unittest
from pathlib import Path
from shutil import copytree

from build_mirror import PREVIOUS, STAGES, frozen, order, other
from build_offset import encode, lines, load_json
from score_mirror import compare, crossover, motion, physical, read, score, verify_train

ROOT = PREVIOUS.parent / "mirror"


class MirrorDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta, _, cls.cases, cls.fit, cls.ref, cls.pf = frozen()
        cls.answers = {k: r["expected"] for k, r in cls.cases.items()}

    def test_mapping_preserves_order_on_every_pass(self):
        old = load_json(PREVIOUS / "train/train-receipt.json")
        new = list(order(self.fit))
        self.assertEqual(len(new), 128)
        self.assertEqual([other(k) for k in new], [s["case_id"] for s in old["step_logs"]])
        self.assertTrue(all(physical(k) == "B" and k == other(other(k)) for k in new))

    def test_same_score_can_mean_all_gain_follows_images_or_none_does(self):
        wrong = {k: v+1 for k, v in self.answers.items()}
        only_a = {k: v + int(physical(k) != "A") for k, v in self.answers.items()}
        only_b = {k: v + int(physical(k) != "B") for k, v in self.answers.items()}
        a = crossover(self.cases, wrong, only_a, only_b)["both_sides"]
        b = crossover(self.cases, wrong, only_a, only_a)["both_sides"]
        c = crossover(self.cases, wrong, only_b, only_a)["both_sides"]
        self.assertEqual((a["seen"], a["opposite"], a["seen_only"]), (64, 0, 64))
        self.assertEqual((b["seen"], b["opposite"], b["different_value"]), (32, 32, 0))
        self.assertEqual((c["seen"], c["opposite"], c["opposite_only"]), (0, 64, 64))

    def test_cannot_pool_one_sided_gains_across_models(self):
        def replies(side):
            return {k: json.dumps({"answer": v + int(physical(k) != side), "unit": self.cases[k]["unit"]})
                    for k, v in self.answers.items()}

        def runs(side):
            return {"base": replies("neither"), **{s: replies(side) for s in STAGES}}

        summary, _, _ = compare(self.cases, runs("A"), runs("B"))
        for side in ("A", "B"):
            decision = summary["decisions"][side]
            self.assertFalse(decision["expand"])
            self.assertTrue(decision["checks"][side]["improved"])
        self.assertEqual(summary["matched"]["e4"]["both_sides"]["seen"], 64)

    def test_fixed_answer_change_is_separate_from_moving_pair(self):
        values = dict(self.answers)
        values["train-point-09-10-low"] += 1
        values["train-point-09-11-high"] = None
        a, b = [x for x in motion(self.cases, values) if x["scene"] == "train-point-09"]
        self.assertTrue(a["moving_both"] and a["fixed_changed"])
        self.assertFalse(a["all_four"])
        self.assertTrue(b["fixed_both"] and b["invalid"])
        self.assertFalse(b["moving_both"] or b["fixed_changed"])

    def test_replay_and_perturbations(self):
        with tempfile.TemporaryDirectory() as temp:
            clone = Path(temp) / "replay"
            copytree(ROOT, clone)
            score(clone, True)
            for name in ("preflight.json", "pixels.json"):
                p = clone / name
                data = p.read_bytes()
                p.write_bytes(data+b" ")
                with self.assertRaises(ValueError):
                    verify_train(clone, self.meta, self.fit, self.ref, self.pf, True)
                p.write_bytes(data)
            receipt = clone / "train/train-receipt.json"
            raw = load_json(receipt)
            raw["step_logs"][0]["case_id"] = other(raw["step_logs"][0]["case_id"])
            receipt.write_bytes(encode(raw))
            with self.assertRaises(ValueError):
                verify_train(clone, self.meta, self.fit, self.ref, self.pf, True)
            receipt.write_bytes((ROOT / "train/train-receipt.json").read_bytes())
            for name, key, reason in [("rain/e4", "rain-47-39-51", "anchor mismatch"),
                                      ("run/repeat", "train-point-09-10-low", "different e4")]:
                pred = clone / name / "predictions.jsonl"
                contents = pred.read_bytes()
                rows = read(pred)
                next(r for r in rows if r["case_id"] == key)["output"] += " "
                pred.write_bytes(lines(rows))
                with self.assertRaisesRegex(ValueError, reason):
                    score(clone, True)
                pred.write_bytes(contents)
            p = clone / "openings-receipt.json"
            receipt = load_json(p)
            receipt["paths"]["integer"][-1] = 330
            p.write_bytes(encode(receipt))
            with self.assertRaisesRegex(ValueError, "token contrast"):
                score(clone, True)


if __name__ == "__main__":
    unittest.main()
