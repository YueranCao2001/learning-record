"""Check exposure order, answer balance, image isolation and subgroup accounting."""
from collections import Counter
from copy import deepcopy
from random import Random
import unittest

from build_dual_v15 import ARMS, SEED, all_pairs, design, validate
from revisit_dual_v15 import questions, summarize
from train_dual_v15 import compare


class TestDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arms,cls.stats = design()

    def test_training_balance(self):
        a,b = (self.arms[k] for k in ARMS)
        self.assertEqual(self.stats["prior_targets"],995)
        self.assertEqual(self.stats["prior_cooccurrences"],4667)
        self.assertEqual(len(self.stats["incidental_train_pairs"]),10)
        key = lambda r:(r["chart_type"],r["tick_step"],r["expected"],r["unit"])
        self.assertEqual(Counter(map(key,a)),Counter(map(key,b)))
        self.assertEqual(Counter(r["question"] for r in a),Counter(r["question"] for r in b))
        self.assertEqual(len({(r["image_path"],r["question"]) for r in a}),36)
        self.assertEqual(len({(r["image_path"],r["question"]) for r in b}),48)
        self.assertEqual(Counter((r["task"],r["value_labels"]) for r in b[24:]),
                         {("read",False):8,("difference",True):8,("highest",True):4,("highest",False):4})

    def test_probe_isolation(self):
        exposures = set().union(*(all_pairs(q["values"]) for q in self.arms["repeat"]))
        probes = self.arms["probe"]
        self.assertEqual(len({tuple(q["operands"]) for q in probes}),16)
        self.assertFalse(any(tuple(q["operands"]) in exposures for q in probes))
        self.assertEqual(len({tuple(r["values"]) for r in probes}),16)
        for start in range(0,64,8):
            for j in range(4):
                x,y = (probes[start+j+offset] for offset in (0,4))
                self.assertFalse(x["value_labels"])
                self.assertTrue(y["value_labels"])
                self.assertTrue(all(x[k]==y[k] for k in ("values","color","question","tick_step","indices")))

    def test_first_exposure_cannot_change(self):
        arms = deepcopy(self.arms)
        a,b = arms["dual"][:2]
        a_id,b_id = a["case_id"],b["case_id"]
        arms["dual"][:2] = [dict(b,case_id=a_id),dict(a,case_id=b_id)]
        with self.assertRaisesRegex(ValueError,"first exposure"):
            validate(arms)

    def test_unequal_token_counts(self):
        records = {}
        order = list(range(48))
        Random(SEED).shuffle(order)
        for arm in ARMS:
            logs = [dict(step=j,case_id=x["case_id"],supervised_tokens=12+len(str(x["expected"])))
                    for j,x in enumerate((self.arms[arm][i] for i in order),1)]
            records[arm] = dict(step_logs=logs,supervised_tokens=sum(r["supervised_tokens"] for r in logs))
        compare(records,self.arms)
        items = records["dual"]["step_logs"]
        items[0]["supervised_tokens"] -= 1
        items[1]["supervised_tokens"] += 1
        with self.assertRaisesRegex(ValueError,"supervision"):
            compare(records,self.arms)

    def test_rewording_is_paired(self):
        qs = questions(self.arms)
        seen = {(r["image_path"],r["question"]) for r in self.arms["repeat"][:24]}
        for i,r in enumerate(qs):
            q = dict(r,image_sha256=r["image_path"],repeat_target=(r["image_path"],r["question"]) in seen)
            q["outputs"] = {name:dict(status="correct",bare_expected=False) for name in ("local",*ARMS)}
            qs[i] = q
        qs[48]["outputs"]["dual"] = dict(status="invalid_json",bare_expected=True)
        qs[0]["outputs"]["dual"]["status"] = "wrong_numeric"
        summary = summarize(qs)["dual"]
        self.assertEqual(summary["reworded"],dict(n=8,valid=7,correct=7,bare_expected=1))
        self.assertEqual(summary["changes"]["lost"],[qs[40]["case_id"]])
        self.assertEqual(len(summary["both"]),11)
        self.assertEqual(summary["repeat_queries"]["n"],12)
        self.assertEqual(summary["alternate_queries"]["n"],12)


if __name__=="__main__":
    unittest.main()
