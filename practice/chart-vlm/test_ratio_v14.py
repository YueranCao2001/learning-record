"""No GPU or external assets. Reconstruct and challenge the v14 comparison."""
from copy import deepcopy
import unittest

from build_ratio_v14 import ARMS, design, validate
from sensitivity_v14 import interaction, scenes, summarize
from train_ratio_v14 import compare


class TestRatio(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.history = design()

    def test_design(self):
        self.assertEqual(self.history,dict(prior_targets=955,prior_cooccurrences=4353))
        self.assertEqual([len(self.data[a]) for a in (*ARMS,"probe")],[48,48,64])
        for a in ARMS:
            for kind in ("bar","line"):
                group = [r for r in self.data[a] if r["chart_type"]==kind]
                self.assertEqual([sum(r["task"]==t for r in group)
                                  for t in ("difference","read","highest")],[12,8,4])
        for a,b,vals in scenes(self.data):
            self.assertEqual(sorted(a["values"]),sorted(vals))
            self.assertEqual([i for i,(x,y) in enumerate(zip(a["values"],vals)) if x!=y],
                             sorted([a["indices"][1],b["indices"][1]]))
            self.assertEqual([vals[q["indices"][0]]-vals[q["indices"][1]] for q in (a,b)],[10,9])

    def test_leakage_and_wrong_truth(self):
        for key,value in (("case_id","replaced"),("question","another"),("expected",10)):
            altered = deepcopy(self.data)
            altered["balanced"][0][key] = value
            with self.assertRaises(ValueError):
                validate(altered)

    def test_step_level_accounting(self):
        logs = {arm:[dict(case_id=r["case_id"],step=i+1,supervised_tokens=len(str(r["expected"]))+12)
                     for i,r in enumerate(self.data[arm])] for arm in ARMS}
        records = {arm:dict(step_logs=ls,supervised_tokens=sum(x["supervised_tokens"] for x in ls))
                   for arm,ls in logs.items()}
        compare(records,self.data)
        # Equal total does not suffice.
        logs["balanced"][0]["supervised_tokens"] -= 1
        logs["balanced"][1]["supervised_tokens"] += 1
        with self.assertRaisesRegex(ValueError,"supervision"):
            compare(records,self.data)

    def test_cancel_context_free_preferences(self):
        self.assertEqual(interaction([6,6,6,6])["signal"],0)
        self.assertEqual(interaction([3,-3,3,-3])["signal"],0)
        self.assertEqual(interaction([3,3,-3,-3])["signal"],0)
        result = interaction([2,-1,-3,4])
        self.assertEqual(result["signal"],5)
        self.assertTrue(result["separated"])
        self.assertFalse(interaction([12,9,7,14])["separated"])

    def test_bad_intervention_or_logits_rejected(self):
        for answers,score in [([9,10,9,10],[2,0,24]),([9,10,10,9],[0,2,24]),
                              ([9,10,10,9],[0,float("nan"),16])]:
            rows = [dict(expected=a,scores={"x":score}) for a in answers]
            with self.assertRaises(ValueError):
                summarize(rows,"x")


if __name__=="__main__":
    unittest.main()
