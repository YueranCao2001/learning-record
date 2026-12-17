"""Exercise first-digit selection, mask validation and gradient direction."""
from importlib.util import find_spec
import unittest

from profile_guard_v24 import margin,summarize
from train_guard_v24 import protect,validate


class Profile(unittest.TestCase):
    def test_full_number_and_unit_required(self):
        rows = [dict(case_id=k,expected=13,tick_step=20) for k in ("hit","wrong","unit")]
        records = {k:dict(input_tokens=3,base=[1,4]+[0]*8,parent=[3,3]+[1]*8)
                   for k in ("hit","wrong","unit")}
        raw = dict(digits=list(range(10)),records=records)
        answers = {k:dict(formatted=dict(status=s,observed=o)) for k,s,o in (
            ("hit","correct",13),("wrong","wrong_numeric",12),("unit","wrong_unit",13))}
        data = summarize(rows,raw,answers,{k:3 for k in records})
        self.assertEqual(data["protected"],["hit"])
        self.assertEqual(data["margin_on_protected"]["parent"]["ties"],1)
        self.assertEqual(data["detail"][0]["digit"],1)

    def test_invalid_scores(self):
        for x in ([0]*9,[0]*11,[0]*9+[float("nan")]):
            with self.assertRaises(ValueError):
                margin(x,1)
        self.assertEqual(margin([2,5,7]+[1]*7,1),-2)


class Objective(unittest.TestCase):
    def test_weighted_and_inactive(self):
        config = dict(weight=.05,margin=1.)
        for arm,eligible in [("plain",True),("guard",False),("guard",True)]:
            target = dict(case_id="x",digit=2,protect=eligible)
            use = arm=="guard" and eligible
            log = dict(case_id="x",digit=2,position=415,logits=[0,4,2]+[0]*7,
                       ce=.2,margin=-2,eligible=eligible,active=use,penalty=3. if use else 0.)
            step = dict(case_id="x",loss=.35 if use else .2)
            validate(log,step,target,arm,config)
            for key,bad in [("digit",1),("active",not use),("margin",1),("ce",.19),("penalty",2.)]:
                with self.assertRaises(ValueError):
                    validate(dict(log,**{key:bad}),step,target,arm,config)

    @unittest.skipUnless(find_spec("torch"),"requires CPU torch in the training environment")
    def test_gradient_direction(self):
        import torch
        scores = torch.tensor([0.,3.,2.]+[0.]*7,requires_grad=True)
        gap,penalty = protect(scores,2,1.)
        self.assertEqual((gap.item(),penalty.item()),(-1.,2.))
        penalty.backward()
        self.assertEqual(scores.grad.tolist(),[0.,1.,-1.]+[0.]*7)
        scores.grad = None
        _,penalty = protect(scores,1,.5)
        penalty.backward()
        self.assertEqual(scores.grad.tolist(),[0.]*10)


if __name__=="__main__":
    unittest.main()
