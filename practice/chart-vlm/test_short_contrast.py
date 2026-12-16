"""Offline tests of the experimental inputs, decisions and replay controls."""
from copy import deepcopy
from pathlib import Path
from shutil import copyfile, copytree
import tempfile
import unittest

from build_short_contrast import P, V3, POOLS, gap_for, lines, read
from compare_release import load_json
from score_short_contrast import PLAN, exact_reload, paired_panel, score, training
from select_difference_v3 import rank_candidates

ROOT = P / "results/2026-12-16/contrast"


class ShortContrastTests(unittest.TestCase):
    def test_crossed_scales_and_shared_anchors(self):
        reference = None
        dev = read(V3/"data/dev/manifest.jsonl") + read(V3/"data/dev/probes.jsonl")
        for pool in POOLS:
            rows = read(ROOT/"data"/(pool+".jsonl"))
            new, replay = rows[:144], rows[144:]
            self.assertEqual(len(replay), 56)
            self.assertEqual(len({r["image_sha256"] for r in rows}), 200)
            for field in ("question", "image_sha256", "source_group", "template_family"):
                self.assertTrue({r[field] for r in rows}.isdisjoint({r[field] for r in dev}))
            for r in new:
                self.assertFalse(r["value_labels"])
                self.assertEqual(r["operands"][0]-r["operands"][1], r["expected"])
                self.assertTrue(set(r["operands"]) <= set(r["values"]))
            for chart in ("bar", "line"):
                for step in (10, 20):
                    actual = [r["expected"] for r in new if r["chart_type"] == chart and r["tick_step"] == step]
                    self.assertEqual(actual, [gap_for(pool, step, i) for i in range(36)])
            design = [[r[k] for k in ("case_id", "question", "unit", "color", "source_group")] +
                      [r["operands"][1], sorted(v for v in r["values"] if v != r["operands"][0])] for r in new]
            if reference is None:
                reference = replay, design
            self.assertEqual((replay, design), reference)

    def test_both_differences_needed_and_no_read_regression(self):
        policy = load_json(P/"difference-protocol-v2.json")
        m = paired_panel({"base": V3/"dev/base"}, {}, load_json(PLAN)["dev"])[0]
        m["synthetic"] = deepcopy(m["base"])
        new = m["synthetic"]["formatted"]

        def passes():
            return rank_candidates(m, ["synthetic"], policy)["selected"] == "synthetic"
        self.assertFalse(passes())
        new["difference"]["strict_correct"] += 1
        self.assertFalse(passes())
        new["axis_only_difference"]["strict_correct"] += 1
        self.assertTrue(passes())
        for group, field in (("read", "strict_correct"), ("read", "answer_correct"),
                             ("numeric", "unit_correct"), ("probes", "answer_correct"), ("probes", "unit_correct")):
            new[group][field] -= 1
            self.assertFalse(passes())
            new[group][field] += 1

    def test_reject_wrong_supervision(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            copytree(ROOT/"data", dest/"data")
            copytree(ROOT/"train/uniform", dest/"train/uniform")
            path = dest/"train/uniform/train-receipt.json"
            obj = load_json(path)
            obj["token_labels"][0][-1] = 0
            path.write_bytes(lines([obj]))
            with self.assertRaisesRegex(ValueError, "label drift"):
                training(dest, "uniform", True)

    def test_replay_and_changed_output(self):
        report = score(ROOT, True)
        target = report["rerun_target"]
        original = ROOT/"dev"/target
        adapter = report["training"][target]["adapter"]
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            copyfile(original/"run-receipt.json", dest/"run-receipt.json")
            rows = read(original/"predictions.jsonl")
            rows[0]["output"] += " "
            (dest/"predictions.jsonl").write_bytes(lines(rows))
            self.assertEqual(exact_reload(original, dest, adapter)["changed"], [rows[0]["case_id"]])


if __name__ == "__main__":
    unittest.main()
