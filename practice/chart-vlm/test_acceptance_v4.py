"""End-to-end acceptance and human-review checks from the archived raw generations."""
from contextlib import redirect_stdout
from io import StringIO
import unittest

from score_response_v4 import DAY, load, read
from score_fresh_v4 import evaluate
from review_chart_gaps import flags

ROOT = DAY/"response-v4"


class FrozenModelTests(unittest.TestCase):
    def test_complete_replay(self):
        with redirect_stdout(StringIO()):
            evaluate(ROOT, True)
        decision = load(ROOT/"independent/decision.json")
        self.assertEqual(decision["decision"]["passed"], [9, 6])
        self.assertEqual(decision["decision"]["failed"], ["difference.strict_correct"])
        self.assertFalse(decision["decision"]["local_pass"])
        self.assertEqual(decision["reload"], {"identical": 80, "changed": []})
        dev = load(ROOT/"reads/scores/selection.json")
        self.assertEqual(dev["selected"], "read")
        self.assertEqual(dev["protection"]["read"]["schema"], 24)
        self.assertTrue(load(ROOT/"reads/scores/regression.json")["may_open_fresh"])

    def test_controlled_movements(self):
        from check_neighbour_v4 import evaluate as check_moves, verify
        folder = ROOT/"neighbour"
        with redirect_stdout(StringIO()):
            check_moves(folder, True)
        totals = load(folder/"audit.json")["totals"]["all"]
        self.assertEqual((totals["correct"], totals["correct_change"], totals["unexpected_changes"]), (23, 4, 2))
        broken = read(folder/"manifest.jsonl")
        broken[0]["values"][0] += 1
        with self.assertRaises(ValueError):
            verify(broken)

    def test_gap_strata(self):
        rows = read(ROOT/"independent/gaps.jsonl")
        for labelled in (False, True):
            groups = [[q for q in rows if q["labelled"] == labelled and
                       (q["expected"] > q["step"])-(q["expected"] < q["step"]) == s] for s in (-1, 0, 1)]
            self.assertEqual([len(g) for g in groups], [3, 2, 3])
            counts = [sum(q["candidate"]["direct"] == q["expected"] for q in g) for g in groups]
            self.assertEqual(counts, [3, 1, 3] if labelled else [0, 1, 3])

    def test_fresh_flags_not_replacements(self):
        path = ROOT/"independent"
        observations = flags(read(path/"candidate/predictions.jsonl"), 16)
        self.assertEqual(observations, read(path/"review.jsonl"))
        truth = {r["case_id"]: r["candidate"]["raw"]["status"] for r in read(path/"paired.jsonl")}
        wrong = {r["case_id"] for r in observations if truth[r["case_id"]] != "correct"}
        alerted = {r["case_id"] for r in observations if r["needs_review"]}
        self.assertEqual(len(alerted & wrong), 4)
        self.assertEqual(sorted(alerted - wrong), ["v4-holdout-01-b", "v4-holdout-07-b"])
        self.assertEqual(wrong - alerted, {"v4-holdout-03-b"})
        self.assertEqual(truth["v4-holdout-06-b"], "wrong_numeric")


if __name__ == "__main__":
    unittest.main()
