"""Causal numeric boundaries, exact competitor choice and treatment-only gradients."""
from types import SimpleNamespace
import unittest

from train_margin_v30 import PREFIX, TOKENS, PLAIN, hinge, instrument, reference, target, validate

try:
    import torch
except ImportError:
    torch = None


class Objective(unittest.TestCase):
    def test_zero_is_not_a_stop_token(self):
        self.assertEqual(target(10),[1,0,10])
        for bad in [True,-1,0,"10"]:
            with self.assertRaises(ValueError):
                target(bad)

    def test_rival_includes_premature_or_missing_stop(self):
        x = [[0.]*11 for _ in range(3)]
        x[0][1] = 3.
        x[1][10] = 2.
        x[2][0] = 4.
        gaps,loss = reference(x,target(10),1.)
        self.assertEqual(gaps,[3.,-2.,-4.])
        self.assertAlmostEqual(loss,8/3)
        with self.assertRaises(ValueError):
            reference(x[:-1],target(10),1.)
        x[0][0] = float('nan')
        with self.assertRaises(ValueError):
            reference(x,target(10),1.)

    def test_reject_wrong_arm_position_loss_target(self):
        q = dict(case_id="test",expected=7)
        log = dict(case_id="test",start=21,pos=27,correct=target(7),values=[[0.]*11]*2,hinge=1.,ce=.4)
        step = dict(case_id="test",loss=.45)
        plan = dict(margin=1.,weight=.05)
        validate(step,log,q,"margin",plan)
        validate(dict(step,loss=.4),log,q,"plain",plan)
        for wrong in [dict(pos=28),dict(ce=.3),dict(correct=target(8)),dict(hinge=0.)]:
            with self.assertRaises(ValueError):
                validate(step,dict(log,**wrong),q,"margin",plan)
        with self.assertRaises(ValueError):
            validate(step,log,q,"plain",plan)


@unittest.skipUnless(torch is not None,"torch environment")
class Gradients(unittest.TestCase):
    def test_only_largest_rival_within_margin_matters(self):
        x = torch.zeros(2,11)
        x[0,4],x[0,10],x[1,10] = .5,1.,4.
        x.requires_grad_()
        loss = hinge(x,[4,10],1.)
        loss.backward()
        self.assertAlmostEqual(loss.item(),.75)
        self.assertEqual(x.grad.nonzero().tolist(),[[0,4],[0,10]])
        self.assertEqual(x.grad[0,4].item(),-.5)
        self.assertEqual(x.grad[0,10].item(),.5)

    def test_preceding_positions_only(self):
        labels = torch.tensor([[-100]*4+PREFIX+[16,15,345,220]])
        enc = {str(i):[15+i] for i in range(10)}
        enc.update({PLAIN:PREFIX,",\n":[345],PLAIN+"10,\n":PREFIX+[16,15,345]})
        proc = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda v,**kwargs:enc[v]))
        for arm in ("plain","margin"):
            batch,hook,logs = instrument(lambda *_:({"labels":labels},10),arm,dict(margin=1.,weight=.05))
            batch(proc,dict(case_id="a",expected=10),None)
            x = torch.zeros(1,14,360,requires_grad=True)
            out = hook(None,(),SimpleNamespace(logits=x,loss=x.sum()*0))
            out.loss.backward()
            positions = x.grad.nonzero()[:,1].unique().tolist()
            self.assertEqual(positions,[9,10,11] if arm=="margin" else [])
            self.assertEqual(logs[0]["correct"],[1,0,10])
            self.assertAlmostEqual(logs[0]["hinge"],1.)


if __name__=="__main__":
    unittest.main()
