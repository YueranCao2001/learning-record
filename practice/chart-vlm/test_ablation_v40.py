"""The ablation is descriptive and must preserve individual differences."""
import unittest

from ablation_v40 import compare, conditional, difference_cases


def row(role, expected, observed, scene=1):
    def field(value):
        return {"formatted": {"observed": value, "status": "correct" if value == expected else "wrong_numeric"}}
    return dict(role=role, case_id=str(scene)+"-"+role, image_id=str(scene), scene=scene, value_labels=False,
                expected=expected, image_sha256="abc", outputs=dict(base=field(0), parent=field(8), vision=field(observed)))


def sample():
    return [row("tick", 10, 7), row("diff", 5, 5), row("inside", 15, 12)]


class AblationTests(unittest.TestCase):
    def test_cancelled_errors(self):
        cases = difference_cases(sample(), ["vision"], True)
        self.assertEqual(cases[0]["truth"], [15, 10])
        self.assertEqual(cases[0]["outputs"]["vision"]["difference_of_reads"], 5)
        self.assertEqual(conditional(cases, ["vision"])["vision"]["hit_other"], 1)

    def test_read_hit_is_not_direct_hit(self):
        cases = difference_cases([row("inside", 5, 5), row("tick", 10, 10), row("diff", 5, 2)], ["vision"], True)
        self.assertEqual(conditional(cases, ["vision"])["vision"]["wrong_despite_reads"], ["1-diff"])

    def test_missing_or_invalid(self):
        data = [row("inside", 5, None), row("tick", 10, 10), row("diff", 5, 2)]
        cases = difference_cases(data, ["vision"], True)
        self.assertIsNone(cases[0]["outputs"]["vision"]["difference_of_reads"])
        for bad in (data[1:], data+data[:1], data[:2]+[row("diff", 6, 6)]):
            with self.assertRaises(ValueError):
                difference_cases(bad, ["vision"], True)

    def test_different_image(self):
        data = sample()
        data[0]["image_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "image drift"):
            difference_cases(data, ["vision"], True)

    def test_turnover_and_scene_removal(self):
        report = compare([row("h", 8, 7), row("m", 7, 7), row("h", 5, 5, 2)])
        self.assertEqual(report["gained"], ["1-m", "2-h"])
        self.assertEqual(report["lost"], ["1-h"])
        self.assertEqual(report["leave_one_scene_out"], [1, 0])

    def test_triangle(self):
        data = [row(role, n, n) for role, n in zip(("h","l","m","hl","hm","ml"), (10,3,7,7,3,4))]
        out = difference_cases(data, ["vision"])
        self.assertEqual(conditional(out, ["vision"])["vision"]["hit_if_both"], 3)


if __name__ == "__main__":
    unittest.main()
