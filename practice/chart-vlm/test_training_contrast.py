"""Offline regression tests for the matched intervention experiment."""

from collections import Counter
from copy import deepcopy
import json
import math
import unittest
from unittest.mock import patch

import point_answer_loss as loss
from point_metrics import validate_scene
import score_point_training as study


class PointTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg, cls.pf, _ = study.frozen()
        cls.palette, cls.distractor = (study.training_manifest(a, cfg) for a in study.ARMS)

    def test_matched_images_and_coverage(self):
        study.match_inputs(self.palette, self.distractor)
        self.assertEqual(sum(x == y for x, y in zip(self.palette, self.distractor, strict=True)), 96)
        scenes = {}
        for row in self.distractor[:64]:
            scenes.setdefault(row["scene_id"], {})[row["variant"]] = row
        cells = Counter(validate_scene(k, v) for k, v in scenes.items())
        self.assertEqual(cells, {(chart, step, labels): (1 if labels else 3)
                                 for chart in ("bar", "line") for step in (10, 20) for labels in (True, False)})

    def test_no_overlap_with_evaluation(self):
        for path in (*study.DATA.values(), study.DAY / "v3-gap/data/fresh"):
            eval_rows = [r for name in ("manifest", "probes")
                         for r in study.read_cases(path / f"{name}.jsonl").values()]
            for key in ("image_sha256", "source_group", "question", "template_family"):
                previous = {r[key] for r in eval_rows}
                self.assertFalse(previous.intersection(r[key] for r in self.palette + self.distractor))

    def test_reject_moving_target_instead(self):
        altered = deepcopy(self.distractor)
        row = altered[1]
        row["values"][row["labels"].index(row["operand_labels"][0])] += 1
        with self.assertRaisesRegex(ValueError, "invalid distractor"):
            study.match_inputs(self.palette, altered)

    def test_reject_masked_label_change(self):
        altered = deepcopy(self.palette)
        altered[-1]["expected"] += 1
        with self.assertRaisesRegex(ValueError, "questions or labels"):
            study.match_inputs(altered, self.distractor)

    def test_selection_cannot_use_point_results(self):
        first = study.panel

        def diagnostic_removed(root, split, runs):
            if split == "points":
                return {}, {}, {}
            return first(root, split, runs)

        with patch.object(study, "panel", diagnostic_removed):
            clean = json.loads(study.evaluate(study.ARCHIVE, True)["selection.json"])
        original = study.load_json(study.ARCHIVE / "scores/selection.json")
        for key in ("selected", "checks", "dev_ranking", "selected_sha256"):
            self.assertEqual(clean[key], original[key])

    def test_weight_geometry(self):
        report = study.load_json(study.ARCHIVE / "updates.json")
        self.assertEqual(report["script_sha256"], study.sha256(study.PROJECT / "compare_point_updates.py"))
        self.assertEqual(report["cross_check"]["expanded_module_pairs"], 112)
        for arm, evidence in report["runs"].items():
            path = study.ARCHIVE / "train" / arm / "train-receipt.json"
            self.assertEqual(evidence["training_receipt_sha256"], study.sha256(path))
            self.assertEqual(evidence["artifact_sha256"], study.load_json(path)["artifact_sha256"])
        geom = report["all"]
        x, y, d = (geom[k + "_frobenius"] for k in ("palette", "distractor", "difference"))
        cosine = (x*x + y*y - d*d) / (2*x*y)
        self.assertTrue(math.isclose(cosine, geom["cosine_similarity"], abs_tol=1e-9))

    def test_opening_and_digits_are_disjoint(self):
        rows = [{"tokens": 10, "digits": 1, "opening": 4, "answer": 2, "other": 16, "digit_hits": 0},
                {"tokens": 11, "digits": 2, "opening": 2, "answer": 1, "other": 8, "digit_hits": 1}]
        agg = loss.aggregate(rows)
        self.assertEqual(agg["total_nll"], 33)
        self.assertEqual(agg["opening_nll"], 3)
        self.assertEqual(agg["digit_nll"], 1)
        self.assertEqual(agg["other_nll"], 1.5)

    def test_loading_order_evidence(self):
        report = study.load_json(study.ARCHIVE / "loading.json")
        self.assertEqual(report["script_sha256"], study.sha256(study.PROJECT / "audit_point_loading.py"))
        self.assertEqual(report["loss_summary_sha256"], study.sha256(study.ARCHIVE / "loss/summary.json"))
        for mode in ("independent", "appended", "same_name_reload"):
            for name, record in report[mode].items():
                self.assertEqual(len(record["cases"]), 4)
                worst = max(abs(r["native_loss"] - r["pooled_loss"]) for r in record["cases"])
                self.assertEqual(worst, record["max_abs_error"])
                if mode == "independent":
                    self.assertLess(worst, report["tolerance"])
                    if name != "base":
                        self.assertEqual(record["tensors"], record["exact"])

    def test_shared_charts_only_for_train_diagnostics(self):
        data = loss.panels()
        self.assertEqual(data["shared"], [r for r in self.distractor if r["variant"].endswith("0")])
        self.assertTrue(all(r["split"] == "dev" for r in data["points"]))
        self.assertEqual(len({r["image_sha256"] for r in data["shared"] + data["points"]}), 64)


if __name__ == "__main__":
    unittest.main()
