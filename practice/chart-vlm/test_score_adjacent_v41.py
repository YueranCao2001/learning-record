"""Synthetic controls for eight-tick high and low interventions. No model dependency."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import score_adjacent_v41 as v


def answer(n, expected, valid=True):
    status = "correct" if n == expected else "wrong_numeric"
    if not valid:
        status = "wrong_unit"
    if n is None:
        status = "invalid_json"
    result = dict(observed=n, status=status, unit_correct=valid and n is not None)
    return dict(raw=result, formatted=result)


def sample(steps=(10, 20, 30)):
    rows = []
    for scene, step in enumerate(steps, 1):
        for j, variant in enumerate(v.VARIANTS):
            high = step*4 + 4 + (2 if variant == "high" else 0)
            low = step*4 - (2 if variant == "low" else 0)
            image = f"{scene}-{variant}"
            for role, y in zip(v.ROLES, [high, low, high-low]):
                rows.append(dict(scene=scene, variant=variant, role=role, expected=y, delta=2, unit="件",
                                 values=[7, high, low, 12, 63], chart_type="line" if scene == 1 else "bar",
                                 top_tick=8*step, tick_step=step, image_id=image, value_labels=False,
                                 image_sha256=f"{scene*3+j:064x}", question=role,
                                 case_id=f"{image}-{role}", answer_type="integer",
                                 task="difference" if role == "diff" else "read",
                                 outputs={m: answer(y, y) for m in v.MODELS}))
    return rows


def wrong(rows, model, scenes, roles, variants=("anchor",)):
    for q in rows:
        if q["scene"] in scenes and q["role"] in roles and q["variant"] in variants:
            q["outputs"][model] = answer(q["expected"] - 1, q["expected"])


class DecisionTests(unittest.TestCase):
    def test_primary_gains_extra_losses(self):
        rows = sample()
        wrong(rows, "parent", (1, 2), ("high", "diff"))
        wrong(rows, "vision", (3,), ("high", "diff"), v.VARIANTS)
        report = v.evaluate(rows)
        self.assertTrue(report["recommend_expansion"])
        self.assertEqual(report["paired"]["both"]["delta"], -1)
        self.assertEqual(report["primary"]["paired"]["both"]["minimum"], 1)
        self.assertEqual(report["extra"]["paired"]["direct"]["delta"], -3)
        self.assertEqual(report["primary"]["overall"]["vision"]["all_three"], 6)
        self.assertEqual(report["overall"]["base"]["reads"], 18)
        self.assertEqual(report["by_chart"]["bar"]["base"]["n"], 6)
        self.assertEqual(report["by_variant"]["low"]["base"]["n"], 3)
        self.assertEqual(report, v.evaluate(list(reversed(rows))))

    def test_single_group_gain_and_extra_cannot_pass(self):
        rows = sample()
        wrong(rows, "parent", (1, 3), ("low", "diff"), v.VARIANTS)
        report = v.evaluate(rows)
        self.assertFalse(report["recommend_expansion"])
        self.assertEqual(report["primary"]["paired"]["both"]["leave_one_out"], {"1": 0, "2": 3})
        self.assertEqual(report["primary"]["paired"]["both"]["delta"], 3)
        self.assertEqual(report["paired"]["both"]["minimum"], 3)

    def test_joint_requirement(self):
        # Gains on separate images can cancel at the joint level. Use four primary scenes.
        rows = sample((10, 20, 10, 20))
        wrong(rows, "parent", (1, 2, 3, 4), ("high", "diff"), ("high", "low"))
        wrong(rows, "vision", (1, 2, 3, 4), ("low",), ("anchor",))
        wrong(rows, "vision", (1, 2, 3, 4), ("diff",), ("low",))
        report = v.evaluate(rows)
        self.assertIsNone(report["extra"])
        self.assertEqual(report["checks"], dict(both_stable_gain=True, direct_stable_gain=True,
                                                all_three_gain=False))
        self.assertFalse(report["recommend_expansion"])

    def test_cancelled_and_wrong_despite_both(self):
        rows = sample()
        wrong(rows, "vision", (1,), ("high", "low"))
        wrong(rows, "vision", (2,), ("diff",))
        m = v.evaluate(rows)["overall"]["vision"]
        self.assertEqual((m["cancelled"], m["wrong_despite_both"], m["direct_without_both"]), (1, 1, 1))
        self.assertEqual((m["difference_of_reads"], m["direct"], m["inconsistent"]), (9, 8, 1))
        self.assertEqual(m["all_three"], 7)

    def test_direction_stability_and_exactness_are_distinct(self):
        rows = sample()
        wrong(rows, "vision", (1,), ("low",), ("anchor", "high"))
        wrong(rows, "vision", (1,), ("high", "diff"), ("high",))
        m = v.evaluate(rows)["scenes"][0]["moves"]
        hi, lo = m["high"]["vision"], m["low"]["vision"]
        self.assertTrue(hi["fixed_stable"] and hi["moved_direction"] and hi["gap_direction"])
        self.assertFalse(hi["fixed_correct"] or hi["moved_exact"] or hi["gap_exact"])
        self.assertTrue(lo["fixed_correct"] and lo["moved_direction"] and lo["gap_exact"])
        self.assertFalse(lo["moved_exact"])

    def test_unusable_values_are_not_stable(self):
        rows = sample()
        for q in rows:
            if q["scene"] == 1 and q["role"] == "high":
                q["outputs"]["base"] = answer(None, q["expected"])
                q["outputs"]["vision"] = answer(q["expected"], q["expected"], False)
        report = v.evaluate(rows)
        self.assertEqual(report["overall"]["base"]["raw_schema"], 24)
        self.assertEqual(report["overall"]["vision"]["wrong_unit"], 3)
        for m in ("base", "vision"):
            self.assertFalse(report["scenes"][0]["moves"]["low"][m]["fixed_stable"])
            self.assertFalse(report["scenes"][0]["moves"]["high"][m]["moved_exact"])
            self.assertEqual(report["movement"][m]["n"], 6)


class InputTests(unittest.TestCase):
    def test_missing_duplicate_or_wrong_scene(self):
        rows = sample()
        for group in (rows[:-1], rows + rows[:1], rows[3:], rows[9:], rows[:9]):
            with self.assertRaises(ValueError):
                v.evaluate(group)

    def test_metadata(self):
        for patchset in (dict(role="mystery"), dict(chart_type="pie"), dict(tick_step=15),
                         dict(value_labels=True), dict(task="difference"), dict(top_tick=160),
                         dict(expected=51), dict(image_id="other"), dict(question="changed"), dict(delta=1)):
            with self.subTest(patchset=patchset), self.assertRaises(ValueError):
                rows = sample()
                rows[0].update(patchset)
                v.evaluate(rows)

    def test_unmatched_change(self):
        rows = sample()
        for q in rows[3:6]:
            q["values"][1] += 1
            if q["role"] != "low":
                q["expected"] += 1
        with self.assertRaisesRegex(ValueError, "unmatched gap"):
            v.evaluate(rows)

    def test_distractor_changed(self):
        rows = sample()
        for q in rows[3:6]:
            q["values"][0] += 1
        with self.assertRaisesRegex(ValueError, "wrong movement"):
            v.evaluate(rows)


class ReceiptTests(unittest.TestCase):
    """Use an in-memory filesystem for synthetic runs. Exercise the real answer parser."""

    def setUp(self):
        self.root = Path("synthetic-panel")
        cases = [{k: v for k, v in row.items() if k != "outputs"} for row in sample()]
        self.files = {self.root/"data/manifest.jsonl": v.lines(cases)}
        original = Path.read_bytes

        def read_bytes(path):
            return self.files[path] if path in self.files else original(path)

        def read_text(path, encoding="utf8", **kwargs):
            return read_bytes(path).decode(encoding)

        self.builder = Mock()
        for target in (patch.dict(sys.modules, {"build_adjacent_v41": SimpleNamespace(build=self.builder)}),
                       patch.object(Path, "read_bytes", read_bytes), patch.object(Path, "read_text", read_text),
                       redirect_stdout(StringIO())):
            target.__enter__()
            self.addCleanup(target.__exit__, None, None, None)
        manifest = v.sha(self.root/"data/manifest.jsonl")
        self.files[self.root/"data/audit.json"] = v.encode(dict(manifest=manifest))
        adapters = v.load(v.DEV)["adapters"]
        for model in v.MODELS:
            receipt = dict(v.load(v.REFERENCE), manifest_sha256=manifest, cases=len(cases),
                           adapter_sha256=adapters.get(model))
            self.files[self.root/model/"run-receipt.json"] = v.encode(receipt)
            self.files[self.root/model/"predictions.jsonl"] = v.lines([
                dict(case_id=q["case_id"], input_tokens=450, generated_tokens=18, image_grid_thw=[1, 30, 48],
                     output=json.dumps(dict(answer=q["expected"], unit=q["unit"]), ensure_ascii=False))
                for q in cases])

    def test_original_bytes_replay(self):
        with patch.object(v, "archive") as saved:
            report = v.score(self.root, False)
        self.builder.assert_called_once_with(self.root)
        folder, payload, replay = saved.call_args.args
        self.assertFalse(replay)
        self.files.update({folder/k: value for k, value in payload.items()})
        self.assertEqual(report["primary"]["overall"]["parent"]["all_three"], 6)
        self.assertEqual(v.score(self.root, True), report)
        self.files[folder/"study.jsonl"] += b" "
        with self.assertRaisesRegex(ValueError, "replay mismatch"):
            v.score(self.root, True)

    def test_swapped_adapter(self):
        self.files[self.root/"parent/run-receipt.json"] = self.files[self.root/"vision/run-receipt.json"]
        with self.assertRaisesRegex(ValueError, "wrong model"):
            v.score(self.root, True)

    def test_equal_input_length_required(self):
        key = self.root/"vision/predictions.jsonl"
        self.files[key] = self.files[key].replace(b'"input_tokens":450', b'"input_tokens":453', 1)
        with self.assertRaisesRegex(ValueError, "input length mismatch"):
            v.score(self.root, True)

    def test_order_and_manifest(self):
        key = self.root/"base/predictions.jsonl"
        self.files[key] = b"\n".join(reversed(self.files[key].splitlines()))
        with self.assertRaisesRegex(ValueError, "order"):
            v.score(self.root, True)
        self.files[self.root/"data/manifest.jsonl"] += b" "
        with self.assertRaisesRegex(ValueError, "manifest changed"):
            v.score(self.root, True)


if __name__ == "__main__":
    unittest.main()
