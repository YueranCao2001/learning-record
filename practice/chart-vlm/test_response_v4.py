"""Regression tests for the full response training and fixed development rules."""
import json
import unittest

from score_response_v4 import inputs, eligibility, DATA, read
from train_response_v4 import target


class ResponseTests(unittest.TestCase):
    def test_old_and_new_shortcuts(self):
        _, stats = inputs()
        self.assertEqual([(g["correct"], g["total"]) for g in stats.values()],
                         [(144, 144), (16, 96), (32, 192)])
        for item in stats["new"]["distribution"]:
            self.assertEqual(sorted(item["gaps"].values()), [4] * 6)

    def test_roundtrip(self):
        for row in read(DATA/"manifest.jsonl"):
            answer = target(row)
            self.assertTrue(answer.startswith('{\n  "answer": '))
            self.assertEqual(json.loads(answer), {"answer": row["expected"], "unit": row["unit"]})
            self.assertNotIn(chr(96), answer)
        with self.assertRaises(ValueError):
            target(dict(task="highest", expected="abc", unit="kg"))
        with self.assertRaises(ValueError):
            target(dict(task="read", expected="45", unit="kg"))

    def test_gates_do_not_compensate_for_one_another(self):
        ranking = dict(dev_ranking=["A", "B"], checks={"A": dict(eligible=True), "B": dict(eligible=False)})
        checks = {"base": dict(highest=4), "A": dict(schema=22, highest=4), "B": dict(schema=24, highest=4)}
        self.assertIsNone(eligibility(ranking, checks))
        checks["A"].update(schema=24, highest=3)
        self.assertIsNone(eligibility(ranking, checks))
        ranking["checks"]["B"]["eligible"] = True
        self.assertEqual(eligibility(ranking, checks), "B")
        checks["A"].update(schema=23, highest=4)
        self.assertEqual(eligibility(ranking, checks), "A")


if __name__ == "__main__":
    unittest.main()
