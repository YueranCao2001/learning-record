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


if __name__=="__main__":
    unittest.main()
