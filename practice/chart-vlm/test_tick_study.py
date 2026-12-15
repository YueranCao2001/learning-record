"""Offline regression checks for the registered development-only tick comparison."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from inspect_tick_errors import inspect_modes
from prefix_metrics import evaluate
from run_tick_dev import FREE, MODELS, MODES, PROJECT, load_json, read_cases, references, selected_ids, validate_inputs
from score_tick_dev import score, verify_run


ARCHIVE = PROJECT / "results/2026-12-15/ticks"


class TickEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.probes, cls.weights = references()

    def test_paired_images_and_control(self):
        files = validate_inputs(ARCHIVE / "images.json")
        images = load_json(ARCHIVE / "images.json")["images"]
        self.assertEqual(len(images), len(self.cases))
        self.assertEqual(len({sha for row in images for sha in row["sha256"].values()}), 96)
        for row in images:
            k = row["case_id"]
            self.assertEqual(files[k], files[k + "-high"])
            self.assertEqual(files[k], files[k + "-low"])
            self.assertEqual(len(set(row["extra_y"])), 8)
            self.assertGreater(row["grid_pixels"], 0)
            self.assertGreater(row["tick_pixels"], 0)
            case = self.cases[k]
            self.assertEqual(row["points_xy"], [[168 + j * 132, 436 - round(v * (300 / (case["tick_step"] * 8)))]
                                                for j, v in enumerate(case["values"])])

    def test_reverse_order_sample(self):
        ids, sample = selected_ids(False), selected_ids(True)
        self.assertEqual(len(ids), 96)
        self.assertEqual(len(sample), 24)
        self.assertEqual([key for key in reversed(ids) if key in sample], sample)
        chart_ids = [k for k in sample if k in self.cases]
        self.assertEqual({c["scene_id"] for c in self.cases.values()},
                         {self.cases[k]["scene_id"] for k in chart_ids})
        self.assertEqual({k + s for k in chart_ids for s in ("", "-high", "-low")}, set(sample))

    def test_ordinal_ruler_is_not_changed_by_extra_lines(self):
        probes = {"p": {"value_labels": False, "scene_id": "a", "expected": 13, "tick_step": 10},
                  "q": {"value_labels": False, "scene_id": "b", "expected": 23, "tick_step": 20}}
        def read(v):
            return {"answer": v, "strict": "wrong_numeric" if v is not None else "invalid_json"}
        rows = {"original": {"p": read(10), "q": read(None)}, "grid": {"p": read(14), "q": read(22)},
                "ticks": {"p": read(15), "q": read(23)}}
        rows["ticks"]["q"]["strict"] = "correct"
        data = inspect_modes(rows, probes)
        self.assertEqual(data["excluded"], ["q"])
        self.assertEqual(data["modes"]["original"]["buckets"]["major"], ["p"])
        self.assertEqual(data["modes"]["grid"]["buckets"]["between"], ["p"])
        self.assertEqual(data["modes"]["ticks"]["buckets"]["mid"], ["p"])
        self.assertEqual(data["modes"]["ticks"]["mean_error_in_original_intervals"], 0.2)
        self.assertEqual(data["omit_scene"]["a"]["ticks"], 1)
        probes["p"]["expected"] = 15
        with self.assertRaises(ValueError):
            inspect_modes(rows, probes)

    def test_changed_chart_hash_rejected(self):
        with TemporaryDirectory() as tmp:
            altered = Path(tmp) / "images.json"
            data = load_json(ARCHIVE / "images.json")
            data["images"][0]["sha256"]["ticks"] = "0" * 64
            altered.write_bytes(json.dumps(data).encode())
            with self.assertRaises(ValueError):
                validate_inputs(altered)

    def test_wrong_model_and_wrong_order_rejected(self):
        prior = load_json(FREE["base"] / "run-receipt.json")
        old = read_cases(FREE["base"] / "predictions.jsonl")
        folder = ARCHIVE / "run/base/original"
        for mode, ids in (("ticks", list(old)), ("original", list(reversed(old)))):
            with self.assertRaises(ValueError):
                verify_run(folder, "base", mode, False, prior, self.weights, old, ids)
        with self.assertRaises(ValueError):
            verify_run(folder, "palette", "original", False, prior, self.weights, old, list(old))
        changed = deepcopy(old)
        changed[next(iter(changed))]["output"] = "different free response"
        with self.assertRaises(ValueError):
            verify_run(folder, "base", "original", False, prior, self.weights, changed, list(old))

    def test_full_replay(self):
        reports = score(ARCHIVE)
        for name, expected in reports.items():
            self.assertEqual(expected, (ARCHIVE / "scores" / name).read_bytes(), name)
        summary = json.loads(reports["summary.json"])
        self.assertEqual((summary["primary"], summary["repeat"]), (864, 216))
        for name in MODELS:
            paired = read_cases(ARCHIVE / "scores" / f"{name}-charts.jsonl")
            self.assertEqual(list(paired), list(self.cases))
            for mode in MODES:
                run = summary["runs"][name][mode]
                self.assertEqual(run["repeated_exact"], 24)
                self.assertFalse(run["missing_eos"])
                rows = evaluate(ARCHIVE / "run" / name / mode, self.cases, self.probes)[0]
                for k, item in paired.items():
                    self.assertEqual(item["expected"], self.cases[k]["operands"] + [self.cases[k]["expected"]])
                    keys = (k + "-high", k + "-low", k)
                    self.assertEqual(item["outputs"][mode]["values"], [rows[i]["answer"] for i in keys])

    def test_reported_flips_are_disjoint_and_conserve_counts(self):
        scores = load_json(ARCHIVE / "scores/summary.json")["runs"]
        for name in MODELS:
            changes = load_json(ARCHIVE / "scores" / f"{name}-changes.json")
            for key, groups in changes.items():
                a, b = key.split("_to_")
                for group, values in groups.items():
                    for task, d in values.items():
                        def total(mode):
                            s = scores[name][mode]["scores"][group][task]
                            return s["strict_correct"] if isinstance(s, dict) else s
                        self.assertFalse(set(d["gains"]) & set(d["losses"]))
                        self.assertEqual(total(b) - total(a), len(d["gains"]) - len(d["losses"]))
                        if "common_valid" in d:
                            n = scores[name][a]["scores"][group][task]["total"]
                            failures = sum(len(d[k]) for k in ("became_valid", "became_invalid", "both_invalid"))
                            self.assertEqual(n, d["common_valid"] + failures)


if __name__ == "__main__":
    unittest.main()
