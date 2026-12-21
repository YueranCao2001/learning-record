"""Offline contracts and optional CPU checks for the paired loss."""
import copy
import math
import unittest

import score_pairs_v49 as mod

try:
    import torch
except ImportError:
    torch = None


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = mod.P/"results/2026-12-21/pairs-v49"
        cls.plan, cls.rows, cls.parent = mod.inputs(cls.root)

    def test_all_examples_once(self):
        steps = mod.schedule(self.rows, self.plan["seed"])
        self.assertEqual(len(steps),512)
        self.assertEqual(len({q["case_id"] for batch in steps for q in batch}),1024)
        self.assertEqual(steps,mod.schedule(self.rows,608))
        self.assertNotEqual(steps,mod.schedule(self.rows,609))

    def test_bad_pair(self):
        for key in ("question","values","expected","role","task","unit","split"):
            with self.subTest(key=key):
                rows=copy.deepcopy(self.rows[:8])
                rows[4][key]="changed"
                with self.assertRaises(ValueError):
                    mod.schedule(rows,608)

    def test_no_adapter_reuse(self):
        for arm in mod.STOPS:
            path=self.root/"train"/arm/"train-receipt.json"
            if not path.exists():
                self.skipTest("training receipts not archived yet")
            record=mod.receipt(self.root,arm,self.plan,self.rows,self.parent,True)
            self.assertIsNone(record["parent"])
            self.assertNotEqual(record["parameter_sha256_before"],self.parent["parameter_sha256_after"])


@unittest.skipIf(torch is None,"PyTorch required for loss and gradient checks")
class ObjectiveTests(unittest.TestCase):
    def test_same_view(self):
        logits=torch.tensor([[[0.,1.],[1.,0.]]]*2,requires_grad=True)
        loss,ce,js=mod.objective(logits,torch.tensor([[1,0]]*2),.12)
        self.assertAlmostEqual(js.item(),0,places=6)
        self.assertAlmostEqual(loss.item(),math.log1p(math.exp(-1)),places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_symmetric_and_bounded(self):
        logits=torch.tensor([[[45.,-45.]],[[-45.,45.]]],requires_grad=True)
        labels=torch.tensor([[1],[1]])
        loss,ce,js=mod.objective(logits,labels,.12)
        self.assertAlmostEqual(js.item(),math.log(2),places=6)
        self.assertEqual(loss.item(),mod.objective(logits.flip(0),labels,.12)[0].item())
        self.assertGreater(loss.item(),ce.item())
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_no_disagreement_on_targets(self):
        with self.assertRaises(ValueError):
            mod.objective(torch.ones(2,1,2),torch.tensor([[1],[0]]),.12)


if __name__=="__main__":
    unittest.main()
