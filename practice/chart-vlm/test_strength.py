"""Decision, artifact identity and post-selection checks."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from build_matched_gap import validate
from build_short_contrast import P, read
from score_matched_gap import aggregate, freeze, score
from score_strength import score as replay_strength

ROOT = P/"results/2026-12-16"


class StrengthTests(unittest.TestCase):
    def test_claim_requires_both_files(self):
        candidate = freeze(ROOT)
        self.assertEqual(len(candidate["gates"]), 7)
        self.assertEqual(candidate["alpha"], 14)
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            for key in candidate["adapter_sha256"]:
                (d/key).write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "incorrect local artifact"):
                freeze(ROOT, d)

    def test_archive_and_regression(self):
        replay_strength(ROOT/"strength", ROOT/"contrast", True)
        self.assertEqual(score(ROOT, True)["candidate"]["n"], 16)

    def test_same_question_and_single_point_change(self):
        rows = read(ROOT/"trio/data/matched.jsonl")
        validate(rows)
        for key in ("question", "color", "operands", "values"):
            data = deepcopy(rows)
            r = data[1]
            if key == "values":
                i = next(j for j in range(5) if j not in (r["target_index"], r["low_index"]))
                r["values"][i] += 1000
            elif key == "operands":
                r["operands"][0] += 1
            else:
                r[key] += "!"
            with self.assertRaises(ValueError):
                validate(data)

    def test_invalid_or_equal_numbers_are_not_a_gain(self):
        group = {"a": [dict(case_id=str(v), expected=v) for v in (4, 5, 10)]}
        for values in ((4, None, 10), (5, 5, 10), (6, 7, 10)):
            pred = {k["case_id"]: dict(observed=v, status="correct" if k["expected"] == v
                                        else ("invalid_json" if v is None else "wrong_numeric"))
                    for k, v in zip(group["a"], values, strict=True)}
            result = aggregate(group, pred)["counts"]
            self.assertEqual(result["adjacent_both"], 0)
            self.assertEqual(result["first_two_plus_one"], int(values[0] == 6))
            self.assertEqual(result["first_two_equal"], int(values[0] == 5))


if __name__ == "__main__":
    unittest.main()
