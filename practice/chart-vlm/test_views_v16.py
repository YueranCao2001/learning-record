"""Offline tests of exposure, isolation and equal supervision without a model."""
from collections import Counter
from copy import deepcopy
from random import Random
import unittest

from build_views_v16 import ARMS, SEED, all_pairs, design, validate
from train_views_v16 import compare


class ViewsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arms,cls.counts = design()
        cls.order = list(range(48))
        Random(SEED).shuffle(cls.order)

    def test_matched_exposure(self):
        fixed,switch = (self.arms[k] for k in ARMS)
        def mix(items):
            return Counter((r["question"],r["expected"],r["value_labels"],r["tick_step"],r["color"])
                           for r in items)
        self.assertEqual(mix(fixed),mix(switch))
        expected = {("difference",False):16,("difference",True):16,("read",False):4,("read",True):4,
                    ("highest",False):4,("highest",True):4}
        for rows in (fixed,switch):
            self.assertEqual(Counter((r["task"],r["value_labels"]) for r in rows),expected)
        seen = set()
        for i in self.order:
            x,y = fixed[i],switch[i]
            self.assertEqual(x["question"],y["question"])
            self.assertEqual(x["expected"],y["expected"])
            self.assertEqual(x["values"],y["values"])
            key = tuple(x["values"])
            self.assertEqual(x["image_path"]!=y["image_path"],key in seen)
            seen.add(key)
        self.assertEqual(len(seen),32)

    def test_exposure_order_sensitive(self):
        arms = deepcopy(self.arms)
        a,b = arms["switch"][:2]
        arms["switch"][:2] = [dict(b,case_id=a["case_id"]),dict(a,case_id=b["case_id"])]
        with self.assertRaisesRegex(ValueError,"first exposure"):
            validate(arms)

    def test_invalid_probe_or_review(self):
        for name,idx,field,val in (("probe",2,"expected",-1),("probe",3,"question","new"),
                                   ("switch",40,"unit","kg"),("fixed",8,"operands",[1,1])):
            with self.subTest(name=name,field=field):
                arms = deepcopy(self.arms)
                arms[name][idx][field] = val
                with self.assertRaises(ValueError):
                    validate(arms)

    def test_no_series_or_pair_overlap(self):
        train = self.arms["fixed"]
        probe = self.arms["probe"]
        self.assertEqual(len({tuple(r["values"]) for r in probe}),24)
        self.assertEqual(len({tuple(r["operands"]) for r in probe if r["task"]=="difference"}),24)
        visible = set().union(*(all_pairs(row["values"]) for row in train))
        self.assertFalse(visible & {tuple(r["operands"]) for r in probe if r["task"]=="difference"})
        self.assertEqual(self.counts,{"prior_targets":1043,"prior_cooccurrences":4917})

    def test_in_sample_lookup_ceiling(self):
        # Diagnostic of this frozen design, not a target for future training sets.
        probe = [q for q in self.arms["probe"] if q["task"]=="difference"]
        self.assertEqual(len({q["question"] for q in probe}),22)
        for arm in ARMS:
            train = [q for q in self.arms[arm] if q["task"]=="difference"]
            for keys,expected in [(("question",), (7,28)),
                                  (("question","tick_step"), (8,32)),
                                  (("question","color"), (8,32))]:
                groups = {}
                for q in train:
                    key = tuple(q[k] for k in keys)
                    groups.setdefault(key,Counter())[q["expected"]] += 1
                self.assertEqual((len(groups),sum(max(c.values()) for c in groups.values())),expected)
            seen = {q["question"] for q in train}
            overlap = [q for q in probe if q["question"] in seen]
            self.assertEqual({q["scene"] for q in overlap},{5,8})
            for q in overlap:
                self.assertNotIn(q["expected"],{r["expected"] for r in train if r["question"]==q["question"]})

    def test_equal_total_tokens_is_not_enough(self):
        logs = [dict(step=j,case_id=self.arms["fixed"][i]["case_id"],supervised_tokens=17)
                for j,i in enumerate(self.order,1)]
        records = {k:dict(step_logs=deepcopy(logs),supervised_tokens=len(logs)*17) for k in ARMS}
        compare(records,self.arms)
        steps = records["fixed"]["step_logs"]
        steps[2]["supervised_tokens"] += 1
        steps[3]["supervised_tokens"] -= 1
        with self.assertRaisesRegex(ValueError,"unequal update"):
            compare(records,self.arms)


if __name__=="__main__":
    unittest.main()
