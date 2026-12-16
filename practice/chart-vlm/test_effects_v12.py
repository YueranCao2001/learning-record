"""Small synthetic checks for paired contrasts, independent of model predictions."""
import json
import unittest

from effects_v12 import ARMS, effects


def panel():
    rows = []
    for scene in range(1, 17):
        step = 10 if scene <= 8 else 20
        for labels in (False, True):
            for task in ("difference", "read"):
                for value in (1, step - 1, step):
                    outputs = {arm: dict(correct=False, observed=0) for arm in ARMS}
                    rows.append(dict(scene=scene, case_id=str(len(rows)), task=task, value_labels=labels,
                                     tick_step=step, expected=value, outputs=outputs))
    return rows


def hit(row, *arms):
    for arm in arms:
        row["outputs"][arm] = dict(correct=True, observed=row["expected"])


class EffectsTest(unittest.TestCase):
    def test_slice_boundaries_and_replay(self):
        rows = panel()
        hit(rows[2], "both")  # Exactly one tick.
        hit(rows[3], "both")  # A small reading is not a small difference.
        hit(rows[102], "control")  # Labelled, tick 20.
        report = effects(rows)
        self.assertEqual(report, json.loads(json.dumps(effects(reversed(rows)))))
        self.assertEqual(report["short"]["n"], 64)
        self.assertEqual(report["short"]["correct"]["both"], 0)
        self.assertEqual(report["regular"]["correct"]["both"], 1)
        self.assertEqual(report["probes"]["correct"]["both"], 1)
        self.assertEqual(report["axis_short"]["correct"]["control"], 0)
        self.assertEqual(report["labels_short"]["correct"]["control"], 1)
        self.assertEqual(report["tick20_short"]["correct"]["control"], 1)
        self.assertEqual(report["tick10"]["correct"]["control"], 0)

    def test_pairing_and_scene_cancellation(self):
        rows = panel()
        hit(rows[0], "both")
        hit(rows[6], "base")  # Same scene, other rendering. Net zero.
        hit(rows[12], "both")
        hit(rows[13], "both")
        hit(rows[24], "base")
        hit(rows[36], "base", "both")
        rows[37]["outputs"]["both"]["observed"] = -1  # Wrong to wrong.
        short = effects(rows)["short"]
        self.assertEqual(short["base_to_both"],
                         dict(n=64, kept=1, gained=3, lost=2, missed=58, net=1, value_changed=6,
                              scenes=dict(won=1, tied=14, lost=1)))
        self.assertEqual(short["control_to_both"]["net"], 4)

    def test_factorial_uses_control_and_keeps_sign(self):
        rows = panel()
        hit(rows[0], "base", "control", "ten", "twenty", "both")
        hit(rows[1], "base", "ten", "both")
        hit(rows[6], "ten", "twenty")
        fx = effects(rows)["tick10_short"]["factorial"]
        self.assertEqual(fx, dict(ten_minus_control=2, both_minus_twenty=0, twenty_minus_control=1,
                                  both_minus_ten=-1, interaction=-2))

    def test_reject_malformed_pairs(self):
        for change in (dict(case_id="1"), dict(scene=2), dict(tick_step=20), dict(outputs={})):
            rows = panel()
            rows[0].update(change)
            with self.assertRaises(ValueError):
                effects(rows)


if __name__ == "__main__":
    unittest.main()
