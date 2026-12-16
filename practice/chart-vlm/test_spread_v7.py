"""Training-side invariants for the v7 spread experiment, without a renderer or GPU."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import unittest

from build_short_contrast import lines
from build_spread_v7 import design, parents, verify


class SpreadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = parents()
        cls.rows = design()
        for row in cls.rows[:128]:
            row["image_sha256"] = sha256(bytes(row["values"])).hexdigest()

    def test_anchors_and_replays(self):
        audit = verify(self.rows)
        self.assertEqual(len(audit["before"]), 5)
        self.assertEqual(len(audit["after"]), 29)
        self.assertEqual(audit["changed_answers"], 88)
        self.assertEqual(audit["midpoint_status_changes"], 2)
        self.assertEqual(lines(self.parent[128:]), lines(self.rows[128:]))
        self.assertEqual([r["case_id"] for r in self.parent], [r["case_id"] for r in self.rows])
        for i in range(0,128,4):
            a,b,c,d = self.rows[i:i+4]
            self.assertEqual(dict(a,case_id=a["case_id"]+"-replay"),b)
            self.assertLess(a["expected"], a["tick_step"])
            self.assertEqual(c["expected"], c["tick_step"])
            self.assertGreater(d["expected"], d["tick_step"])
            self.assertEqual(len({r["operands"][1] for r in (a,b,c,d)}),1)

    def test_only_targets_changed(self):
        mutable = {"values","operands","expected","image_sha256"}
        for old,new in zip(self.parent[:128], self.rows[:128], strict=True):
            self.assertEqual({k:v for k,v in old.items() if k not in mutable},
                             {k:v for k,v in new.items() if k not in mutable})
            hi,lo = [old["values"].index(n) for n in old["operands"]]
            self.assertNotEqual(old["values"][lo], new["values"][lo])
            self.assertEqual([new["values"][hi],new["values"][lo]], new["operands"])
            self.assertEqual(new["values"][hi]-new["values"][lo], new["expected"])
            for j in set(range(5))-{hi,lo}:
                self.assertEqual(old["values"][j], new["values"][j])

    def test_balance(self):
        def profile(rows):
            lows, counts, totals = Counter(), Counter(), Counter()
            for row in rows[:128]:
                step, gap = row["tick_step"], row["expected"]
                side = (gap>step)-(gap<step)
                lows[row["chart_type"],step,row["operands"][1]] += 1
                for field in ("color","wording","repeat"):
                    key = row["chart_type"],step,side,field,row[field]
                    counts[key] += 1
                    totals[key] += gap
            return lows,counts,totals

        self.assertEqual(profile(self.parent), profile(self.rows))
        self.assertEqual(sum(len(str(r["expected"])) for r in self.rows[:128]) -
                         sum(len(str(r["expected"])) for r in self.parent[:128]), 16)

    def test_reject_question_or_operand_change(self):
        for field,value in (("question","?"), ("expected",0), ("operands",[3,2])):
            with self.subTest(field=field):
                rows = deepcopy(self.rows)
                rows[0][field] = value
                with self.assertRaisesRegex(ValueError,"training row drift"):
                    verify(rows)

    def test_reject_anchor_or_replay_change(self):
        rows = deepcopy(self.rows)
        rows[-1]["question"] = "?"
        with self.assertRaisesRegex(ValueError,"anchor drift"):
            verify(rows)
        rows = deepcopy(self.rows)
        rows[1]["image_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError,"replay drift"):
            verify(rows)

    def test_reject_prior_image(self):
        rows = deepcopy(self.rows)
        rows[2]["image_sha256"] = self.parent[2]["image_sha256"]
        with self.assertRaisesRegex(ValueError,"prior image"):
            verify(rows)


if __name__=="__main__":
    unittest.main()
