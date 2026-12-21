"""Check the three supervision streams and the selection boundary without inference."""
from collections import Counter
import copy
from pathlib import Path
import tempfile
import unittest

import score_sprint_v52 as s
import verify_sprint_v52 as verifier


class Mixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=s.DAY/"mix-v52"
        cls.plan,cls.rows,cls.initial=s.inputs(cls.root)
        cls.groups=s.groups(cls.rows,cls.root.name)

    def test_each_step(self):
        self.assertEqual(len(self.groups),32)
        for read,marked,plain in self.groups:
            self.assertEqual([q["task"] for q in (read,marked,plain)],["read","difference","difference"])
            self.assertEqual([q["value_labels"] for q in (read,marked,plain)],[False,True,False])
            self.assertEqual(len({(q["chart_type"],q["tick_step"]) for q in (read,marked,plain)}),1)
            self.assertEqual(plain["expected"]*2+2,plain["tick_step"])

    def test_prefix_balanced(self):
        for steps in (8,32):
            for stream in zip(*self.groups[:steps]):
                summary=Counter((q["tick_step"],q["chart_type"]) for q in stream)
                self.assertEqual(len(summary),4)
                self.assertEqual(set(summary.values()),{steps//4})

    def test_inputs_are_exact_training_rows(self):
        for name,stream in zip(("pairs-v49","recall-v51","mid-v50"),zip(*self.groups),strict=True):
            rows={q["case_id"]:q for q in s.read(s.DAY/name/"data/manifest.jsonl")}
            for q in stream:
                self.assertEqual(rows[q["case_id"]],q)

    def test_nontraining_input(self):
        corrupt=copy.deepcopy(self.rows)
        corrupt[-1]["split"]="dev"
        with self.assertRaises(ValueError):
            s.groups(corrupt,self.root.name)

    def test_saved_gradient_accounting(self):
        for arm in s.STOPS[self.root.name]:
            run=s.receipt(self.root,arm,self.plan,self.rows,self.initial,True)
            self.assertEqual(run["training_cases"],3*run["steps"])
            self.assertEqual(run["parent"],self.initial["artifact_sha256"])
            self.assertEqual(run["parameter_sha256_before"],self.initial["parameter_sha256_after"])

    def test_veto_no_bypass(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/"mix-v52"
            self.assertFalse(verifier.verify(root)["local_pass"])
            (root/"scores").mkdir(parents=True)
            (root/"scores/regression.json").touch()
            with self.assertRaises(ValueError):
                verifier.verify(root)

    def test_all_plans(self):
        for name,(lr,weights) in s.CONFIG.items():
            self.assertAlmostEqual(sum(weights),1)
            self.assertTrue(all(w>0 for w in weights))
            self.assertGreater(lr,0)
            self.assertEqual(list(s.STOPS[name].values()),sorted(s.STOPS[name].values(),reverse=True))


class MatchedViews(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=s.DAY/"scale-v53"
        cls.plan,cls.rows,cls.initial=s.inputs(cls.root)
        cls.steps=s.groups(cls.rows,cls.root.name)

    def test_order_and_alignment(self):
        self.assertEqual(len(self.steps),64)
        for a,b in zip(self.steps[::2],self.steps[1::2],strict=True):
            self.assertEqual({a[0]["view"],b[0]["view"]},{"coarse","dense"})
            self.assertEqual(len({row["scene"] for row in a+b}),1)
            for left,right in zip(a,b,strict=True):
                for key in ("task","values","indices","labels","expected","question","top_tick"):
                    self.assertEqual(left[key],right[key])
                self.assertNotEqual(left["image_sha256"],right["image_sha256"])

    def test_missing_pair_is_rejected(self):
        corrupt=copy.deepcopy(self.rows)
        corrupt[3]["scene"]+=1
        with self.assertRaisesRegex(ValueError,"unpaired scale"):
            s.groups(corrupt,self.root.name)

    def test_text_is_not_a_training_input(self):
        probes=s.read(self.root/"data/text.jsonl")
        self.assertEqual(len(probes),32)
        self.assertTrue({q["case_id"] for q in probes}.isdisjoint(q["case_id"] for q in self.rows))
        for i,q in enumerate(probes):
            high,low,diff=self.rows[6*i:6*i+3]
            self.assertEqual(q["operands"],[high["expected"],low["expected"]])
            self.assertEqual(q["expected"],high["expected"]-low["expected"])
            self.assertEqual(q["expected"],diff["expected"])

    def test_prefixes_start_from_the_same_parent(self):
        for arm in s.STOPS[self.root.name]:
            run=s.receipt(self.root,arm,self.plan,self.rows,self.initial,True)
            self.assertEqual(run["training_cases"],3*run["steps"])
            self.assertEqual(run["step_logs"][-1]["ids"],
                             [r["case_id"] for r in self.steps[run["steps"]-1]])


@unittest.skipUnless((s.DAY/"final-v54/train/s032/train-receipt.json").exists(),
                     "combined run has not been executed")
class JointUpdates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=s.DAY/"final-v54"
        cls.plan,cls.rows,cls.initial=s.inputs(cls.root)
        cls.steps=s.groups(cls.rows,cls.root.name)

    def test_fourth_read_is_dense(self):
        self.assertEqual(len(self.steps),32)
        seen=set()
        for a,b,c,d in self.steps:
            self.assertEqual((d["view"],d["task"],d["value_labels"]),("dense","read",False))
            self.assertEqual(len({(r["chart_type"],r["tick_step"]) for r in (a,b,c,d)}),1)
            self.assertNotIn(d["image_sha256"],seen)
            seen.add(d["image_sha256"])

    def test_early_and_late_are_balanced(self):
        for arm,n in s.STOPS[self.root.name].items():
            run=s.receipt(self.root,arm,self.plan,self.rows,self.initial,True)
            self.assertEqual(run["training_cases"],4*n)
            self.assertEqual(run["parent"],self.initial["artifact_sha256"])
            for stream in zip(*self.steps[:n],strict=True):
                counts=Counter((q["chart_type"],q["tick_step"]) for q in stream)
                self.assertEqual(sorted(counts.values()),[n//4]*4)


class Comparisons(unittest.TestCase):
    def test_profile_excludes_labelled_and_read(self):
        from compare_sprint_v54 import profile
        rows = s.read(s.DAY/"mix-v52/transfer/data/combined.jsonl")
        result = profile(rows)
        self.assertEqual((result["images"],result["questions"],result["below_tick"]),(16,48,38))

    def test_unchanged_number_is_not_automatically_correct(self):
        from compare_sprint_v54 import compare
        rec = compare(s.DAY/"mix-v52")
        labels = rec["labelled"]["mix"]
        self.assertEqual((labels["truth_four"],labels["answered_four"],labels["false_four"]),(5,20,16))
        self.assertEqual(labels["lost_to_four"],8)

    def test_triangle_completeness(self):
        from compare_sprint_v54 import bias, subset
        rows = s.read(s.DAY/"mix-v52/scores/transfer.jsonl")
        marked = subset(rows,"difference",True)
        with self.assertRaisesRegex(ValueError,"missing triangle"):
            bias(marked[1:],"mix")


if __name__=="__main__":
    unittest.main()
