"""Offline verification of localization and matched-scale charts. No model or PNGs."""

from copy import deepcopy
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest

from run_encoder_shift import choose, near, stable
from score_encoder_shift import read_rows, report, validate
from measure_scale_peaks import SCALE
from score_scale_shift import (ALL, ENC, evaluate, gate, geometry, load_json, original_cell,
                               original_panel, panel, records)


class EncoderDiagnosis(unittest.TestCase):
    def test_replay_and_decision(self):
        data = report(ENC)
        self.assertEqual(data, (ENC / "summary.json").read_bytes())
        evidence = json.loads(data)
        self.assertEqual(evidence["train_hits"], dict(l2=6, normalized=5))
        self.assertFalse(evidence["stable"])
        axis = evidence["axis"]["target"]
        self.assertEqual([axis[k] for k in ("total", "global_hits", "direction_hits", "moved_above_other_four")],
                         [16, 0, 10, 15])
        self.assertEqual(axis["deep_l2_hits"], [15, 2, 2])

    def test_localization_uses_neither_direction_nor_endpoint(self):
        self.assertTrue(near([6, 8], [7, 7]))
        self.assertFalse(near([5, 7], [7, 7]))
        self.assertEqual(choose([])[0], "l2")
        edges = read_rows(ENC / "run/micro.jsonl")
        relevant = [e for e in edges if not e["labelled"] and e["kind"] != "distractor"]
        for e in relevant[:12]:
            e["l2"]["peak"] = e["centers"][e["moved"]]
        self.assertFalse(stable(edges, "l2"))  # fourth scene never located
        for e in relevant[12:14]:
            e["l2"]["peak"] = e["centers"][e["moved"]]
        self.assertTrue(stable(edges, "l2"))

    def test_wrong_reference_and_wrong_window(self):
        cases = records()["micro"]
        self.assertEqual(len(cases), 48)
        geom = list(geometry("micro", cases))
        self.assertEqual(geom[0]["centers"][3], (7, 17))
        self.assertEqual(geom[4]["moved"], 2)  # the distractor is not the point being asked about
        rows = read_rows(ENC / "run/micro.jsonl")
        bad = deepcopy(rows[0])
        bad["moved"] = 2
        with self.assertRaisesRegex(ValueError, "geometry"):
            validate(bad, geom[0], "micro")
        bad = deepcopy(rows[0])
        bad["l2"]["peak"] = bad["centers"][3]
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            validate(bad, geom[0], "micro")

    def test_repeat_drift(self):
        with TemporaryDirectory() as tmp:
            dst = Path(tmp) / "run"
            copytree(ENC, dst)
            path = dst / "recheck/receipt.json"
            receipt = load_json(path)
            receipt["features"]["micro"]["unit-dev-01-00"] = "0"*64
            path.write_text(json.dumps(receipt), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "reverse"):
                report(dst)


class ScaleDiagnosis(unittest.TestCase):
    def test_center_mapping_and_padding(self):
        self.assertEqual(original_cell("full", [31, 49]), [15, 24])
        self.assertEqual(original_cell("full", [14, 35]), [7, 17])
        self.assertEqual(original_cell("crop", [15, 24]), [8, 12])
        for row in (0, 1, 30, 31):
            self.assertIsNone(original_cell("crop", [row, 20]))
        with self.assertRaises(ValueError):
            original_cell("full", [0, 50])

    def test_each_condition_matters(self):
        original = panel(SCALE, "original", {"original": original_panel()})[3]
        trial = deepcopy(original)
        increment = [("questions", "axis", "direct_correct"), ("questions", "axis", "probe_correct"),
                     ("groups", "axis", "target", "both_strict"), ("groups", "axis", "target", "all_deltas_correct")]
        for item in increment:
            self.assertFalse(all(gate(original, trial).values()))
            node = trial
            for name in item[:-1]:
                node = node[name]
            node[item[-1]] += 1
        self.assertTrue(all(gate(original, trial).values()))
        trial["questions"]["labelled"]["direct_correct"] -= 1
        self.assertFalse(all(gate(original, trial).values()))

    def test_replay(self):
        files = evaluate(SCALE)
        for name, blob in files.items():
            self.assertEqual((SCALE / "scores" / name).read_bytes(), blob)
        self.assertEqual(len(files["main.jsonl"].splitlines()), 48)
        self.assertEqual(len(files["probes.jsonl"].splitlines()), 96)
        summary = json.loads(files["summary.json"])
        for mode in ALL:
            self.assertEqual(len(files[mode + "-pairs.jsonl"].splitlines()), 56)
            rows = [json.loads(s) for s in files[mode + "-pairs.jsonl"].splitlines()]
            targets = [r for r in rows if not r["value_labels"] and r["kind"] != "distractor"]
            self.assertEqual(len(targets), 16)
            self.assertEqual(summary["spatial"][mode]["axis"]["hits"],
                             [sum(r["located"][i] for r in targets) for i in range(4)])


if __name__ == "__main__":
    unittest.main()
