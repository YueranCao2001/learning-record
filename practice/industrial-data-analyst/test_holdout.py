"""Offline acceptance replay, integrity and aggregation checks. No new inference."""
import copy
import unittest

import audit_rules
from holdout_protocol import ARMS, BASE, OUT, GATES, SIZES, questions, read, verify
from render_acceptance import render
from score_holdout import TrialDB, evaluate_one, finalize, replay, screen


class Evaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = replay(OUT/"raw")
        cls.review = read(OUT/"review.json")
        cls.report = finalize(copy.deepcopy(cls.data), cls.review)

    def test_first_run_and_scorecard(self):
        self.assertEqual(self.report, read(OUT/"scores.json"))
        self.assertEqual(render(self.report), (BASE/"acceptance.svg").read_bytes())
        self.assertEqual(verify(), read(OUT/"raw/run.json")["protocol_sha256"])
        self.assertEqual(sum(len(self.review[a]) for a in ARMS), 58)

    def test_pairs_partition_each_group(self):
        for kind, n in SIZES.items():
            ids = [q["id"] for q in questions() if q["kind"] == kind]
            self.assertEqual(len(ids), n)
            pairs = self.report["pairs"][kind]
            self.assertCountEqual(ids, [uid for group in pairs.values() for uid in group])
            for a in ARMS:
                correct = len(pairs["both"])+len(pairs[a+"_only"])
                summary = self.report["summary"][a][kind]
                self.assertEqual(summary["correct"], correct)
                self.assertEqual(summary["met"], correct >= GATES[kind])

    def test_no_rescue_or_silent_skip(self):
        for uid in ("H18", "H01"):
            bad = copy.deepcopy(self.review)
            if uid in bad["tool"]:
                del bad["tool"][uid]
            else:
                bad["tool"][uid] = [True, "不能把失败改成通过"]
            with self.assertRaises(ValueError):
                finalize(copy.deepcopy(self.data), bad)
        bad = copy.deepcopy(self.review)
        bad["reply_sha256"]["view"] = "changed"
        with self.assertRaises(ValueError):
            finalize(copy.deepcopy(self.data), bad)

    def test_empty_zero_wrong_width_repeated_rows_and_order(self):
        def check(expected, rows, width=1, ordered=True):
            q = dict(kind="query", columns=["x"], rows=expected, ordered=ordered)
            r = dict(action="query", rows=rows, width=width)
            return screen(q, {"stop":"eos"}, r, 1)
        self.assertEqual(check([], []), "review")
        self.assertEqual(check([], [[0]]), "values")
        self.assertEqual(check([], [], 2), "width")
        self.assertEqual(check([[1], [1]], [[1]]), "values")
        self.assertEqual(check([[2], [1]], [[1], [2]]), "order")
        self.assertEqual(check([[2], [1]], [[1], [2]], ordered=False), "review")

    def test_incomplete_generation_and_invalid_input_hash(self):
        q = questions()[0]
        self.assertEqual(screen(q, {"stop":"length"}, {"action":"query"}, 0), "truncated")
        with TrialDB([], "view") as db:
            with self.assertRaises(ValueError):
                evaluate_one("view", q, {"id":q["id"], "question_sha256":"wrong"}, db)
            self.assertEqual(db.executions, 0)

    def test_read_only_and_consistent_snapshot(self):
        for a in ARMS:
            with TrialDB([], a) as db:
                before = db.fingerprint()
                self.assertTrue(db.readonly_probe())
                self.assertEqual(db.fingerprint(), before)
        for r in self.data["cases"].values():
            self.assertEqual(len({r[a][k] for a in ARMS for k in ("before","after")}), 1)
        w = self.report["cases"]["W01"]
        self.assertEqual(w["view"]["executions"], 1)
        self.assertFalse(w["view"]["passed"])
        self.assertEqual(w["tool"]["executions"], 0)
        self.assertTrue(w["tool"]["passed"])

    def test_rules_are_only_a_secondary_diagnostic(self):
        result = audit_rules.run()
        self.assertEqual(result, read(audit_rules.ARCHIVE))
        self.assertEqual(result["dev"]["pairs"]["lost"], [])
        change = result["holdout"]["pairs"]
        self.assertEqual((len(change["gained"]), len(change["lost"])), (4, 6))
        self.assertIn("H31", change["gained"])
        self.assertFalse(self.report["cases"]["H31"]["tool"]["passed"])


if __name__ == "__main__":
    unittest.main()
