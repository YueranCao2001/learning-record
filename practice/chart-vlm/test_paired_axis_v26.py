"""Check the supplementary analysis independently of GPU execution."""
import unittest

from paired_axis_v26 import ARMS, compare, matched_reads
from range_residual_v25 import coverage


def sample(scene, role, labels=False, offsets=(0, 1, -1)):
    outputs = {}
    for arm, delta in zip(ARMS, offsets, strict=True):
        outputs[arm] = {"formatted": dict(observed=80 + delta, unit_correct=True,
                                        status="correct" if not delta else "wrong_numeric")}
    return dict(case_id=f"{scene}/{role}/{labels}", task="read", value_labels=labels,
                scene=scene, role=role, values=[80, 82, 83, 70, 66], expected=80,
                question="q", unit="u", chart_type="line", tick_step=10,
                top_tick=100, outputs=outputs)


class PairedTest(unittest.TestCase):
    def test_units_and_error_sign(self):
        wrong_unit = sample(2, "l", offsets=(0, 0, 0))
        wrong_unit["outputs"]["axis"]["formatted"].update(unit_correct=False, status="wrong_unit")
        report = compare([sample(1, "l"), wrong_unit])
        self.assertEqual(report["arms"]["axis"]["correct"], 0)
        self.assertEqual(report["arms"]["axis"]["minus_one"], 1)
        self.assertEqual(report["arms"]["parent"]["plus_one"], 1)
        self.assertEqual(report["arms"]["axis"]["numeric_and_unit"], 1)
        self.assertEqual(report["axis_vs"]["base"]["lost"], 2)

    def test_drop_scene_not_question(self):
        part = [sample(1, "h"), sample(1, "m"), sample(2, "l", offsets=(1, 0, 0))]
        transition = compare(part)["axis_vs"]["base"]
        self.assertEqual(transition["net"], -1)
        self.assertEqual(transition["drop_one_scene_net"], [-2, 1])
        with self.assertRaises(ValueError):
            compare(part + part)

    def test_eight_inclusive(self):
        row = sample(1, "h")
        self.assertEqual(coverage(row), 0)
        self.assertEqual(coverage(dict(row, expected=81)), 1)
        self.assertEqual(coverage(dict(row, task="difference", operands=[82, 81])), 2)

    def test_align_by_scene_and_role(self):
        data = [sample(i, r, b, offsets=(int(b), int(not b), 0))
                for b in (False, True) for i in range(1, 17) for r in "hml"]
        result = matched_reads(data[::2] + data[1::2])
        self.assertEqual(result["axis"]["both"], 48)
        self.assertEqual(result["base"]["axis_only"], 48)
        self.assertEqual(result["parent"]["labels_only"], 48)
        data[-1]["question"] = "different"
        with self.assertRaises(ValueError):
            matched_reads(data)
        with self.assertRaises(ValueError):
            matched_reads(data[1:])


if __name__ == "__main__":
    unittest.main()
