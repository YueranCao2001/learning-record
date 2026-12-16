"""Offline checks of error accounting, paired gains and the v12 reference numbers."""
import json
from pathlib import Path
import unittest

from frequency_v13 import TOP_FIVE, analyze


def panel():
    rows = []
    for scene in range(1, 17):
        tick = 10 if scene <= 8 else 20
        for labels in (False, True):
            for task in ("difference", "read"):
                for expected in (3, 4, tick):
                    outputs = {k:dict(correct=False, observed=None) for k in ("a", "b")}
                    rows.append(dict(case_id=str(len(rows)), scene=scene, task=task, expected=expected,
                                     value_labels=labels, tick_step=tick, outputs=outputs))
    return rows


class FrequencyTests(unittest.TestCase):
    def test_error_flows_and_scene_cancellation(self):
        rows = panel()
        for index, old, new in ((0, 4, 3), (1, 9, 7), (2, 9, 4), (6, 3, 20)):
            rows[index]["outputs"] = {arm:dict(observed=x, correct=x == rows[index]["expected"])
                                      for arm, x in (("a", old), ("b", new))}
        report = analyze(rows, "a", "b")
        self.assertEqual(report, json.loads(json.dumps(analyze(reversed(rows), "a", "b"))))
        all_diff = report["all"]
        self.assertEqual(all_diff["from_top_five"], dict(corrected=1, other_wrong=1, still_top_five=1))
        self.assertEqual(all_diff["new_top_five"], 1)
        self.assertEqual(all_diff["scenes"], dict(won=0, tied=16, lost=0))
        self.assertEqual(all_diff["errors"]["a"]["by_value"]["9"], 2)
        self.assertEqual(report["labels"]["lost"], 1)
        self.assertEqual(report["axis"]["gained"], 1)
        self.assertEqual(report["regular"]["n"], 32)
        self.assertEqual(report["target_in"]["n"], 64)
        self.assertEqual(report["target_out"]["n"], 32)

    def test_strict_errors_and_probes(self):
        rows = panel()
        # Correct number with a wrong unit stays an error. A correct high-frequency value is not one.
        rows[1]["outputs"]["a"].update(observed=4, observed_unit="bad")
        rows[1]["outputs"]["b"].update(observed=4, correct=True)
        rows[3]["outputs"]["a"].update(observed=40)
        report = analyze(rows, "a", "b")
        self.assertEqual(report["all"]["errors"]["a"]["in_top_five"], 1)
        self.assertEqual(report["all"]["errors"]["b"]["in_top_five"], 0)
        self.assertEqual(report["probes"]["errors"]["a"]["by_value"]["40"], 1)
        self.assertEqual(report["target_in"]["from_top_five"]["corrected"], 1)

    def test_invalid_panel(self):
        for update in (dict(scene=2), dict(case_id="1"), dict(tick_step=20), dict(outputs={})):
            rows = panel()
            rows[0].update(update)
            with self.assertRaises(ValueError):
                analyze(rows, "a", "b")
        with self.assertRaises(ValueError):
            analyze(panel()[:-1], "a", "b")
        with self.assertRaises(ValueError):
            analyze(panel(), "a", "a")

    def test_reference_and_totals(self):
        path = Path(__file__).parent/"results/2026-12-16/density-v12/scores/panel.jsonl"
        report = analyze(map(json.loads, path.read_bytes().splitlines()), "base", "both")
        self.assertEqual(TOP_FIVE, (20, 4, 9, 40, 10))
        self.assertEqual(report["axis"]["errors"]["both"]["in_top_five"], 37)
        self.assertEqual(report["labels"]["errors"]["both"]["by_value"]["4"], 9)
        self.assertEqual(report["short"]["correct"], dict(base=31, both=18))
        for s in report.values():
            self.assertEqual(s["net"], sum(s["scene_net"].values()))
            self.assertEqual(s["n"], sum(s[k] for k in ("kept", "gained", "lost", "missed")))
            self.assertEqual(s["errors"]["base"]["in_top_five"], sum(s["from_top_five"].values()))
            self.assertEqual(s["errors"]["both"]["in_top_five"],
                             s["from_top_five"]["still_top_five"] + s["new_top_five"])


if __name__ == "__main__":
    unittest.main()
