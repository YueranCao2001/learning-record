"""A reversal requires a particular wrong value with the right unit, not just an error."""
import unittest

from build_step_v17 import design
from shift_step_v17 import MODELS, rule, shifted, summarize


class ShiftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [q for q in design()[0]["probe"] if q["role"]=="diff"]

    def test_reverse_rule_preserve_target(self):
        for source in self.rows:
            old = dict(source,image_sha256="fixture")
            before = list(old["values"])
            r = shifted(old)
            self.assertEqual(old["values"],before)
            self.assertEqual(r["expected"],rule(old))
            self.assertEqual(19-r["expected"],rule(r))
            self.assertEqual(r["operands"][0]-r["operands"][1],r["expected"])
            self.assertEqual([y-x for x,y in zip(before,r["values"])],
                             [r["shift"] if i in r["indices"] else 0 for i in range(5)])

    def test_specific_flips(self):
        rows = []
        for r in self.rows:
            if r["scene"]>8:
                continue
            v = r["gap"]
            before = dict(observed=v,observed_unit="kg",status="correct",unit_correct=True)
            after = dict(before,observed=19-v,status="wrong_numeric")
            if r["scene"]==1:
                after.update(unit_correct=False,observed_unit="g",status="wrong_unit")
            if r["scene"]==2:
                after.update(observed=13)
            rows.append(dict(r,source_id=r["case_id"],answers={a:dict(before=before,after=after) for a in MODELS}))
        for block in summarize(rows)["paired"].values():
            self.assertEqual(len(block["rule_reversal"]),12)
            self.assertEqual(block["changes"]["lost"],16)
            self.assertEqual(block["pairs_before"],list(range(1,9)))
            self.assertEqual(block["pairs_after"],[])


if __name__=="__main__":
    unittest.main()
