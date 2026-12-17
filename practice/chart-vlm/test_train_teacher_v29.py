"""Synthetic guards on input selection, causal position and gradient flow."""
from types import SimpleNamespace
import unittest

from train_teacher_v29 import cosine, instrument, validate
from screen_teacher_v29 import decision
from build_teacher_v29 import controls
from prefix_triad_v23 import PLAIN

try:
    import torch
except ImportError:
    torch = None


class TeacherScreen(unittest.TestCase):
    def test_only_arithmetic_can_authorize(self):
        rows = [dict(case_id=str(i),expected=20,output=PLAIN+"20,",
                     arithmetic=dict(status="wrong_numeric"),direct=dict(status="wrong_numeric"),
                     given_text=dict(status="correct")) for i in range(48)]
        self.assertFalse(decision(rows)["may_train"])
        rows[1]["arithmetic"]["status"] = "correct"
        self.assertEqual(decision(rows)["eligible"],["1"])
        self.assertTrue(decision(rows)["may_train"])
        rows[2]["direct"]["status"] = "correct"
        self.assertFalse(decision(rows)["may_train"])
        with self.assertRaises(ValueError):
            decision(rows+[rows[0]])

    def test_no_repeated_examples_or_second_views(self):
        rows = [dict(scene=i,case_id=str(i),image_sha256=str(i),copy=1,task="difference",split="train",
                     value_labels=False,values=[i+30,i],indices=[0,1],operands=[i+30,i],expected=30,
                     operand_labels=["A","B"],unit="x",question="Q") for i in range(1,49)]
        self.assertEqual([len(x) for x in controls(rows).values()],[48,48])
        rows[0]["copy"] = 2
        with self.assertRaises(ValueError):
            controls(rows)
        with self.assertRaises(ValueError):
            controls([rows[1]]+rows[1:])

    def test_recompute_loss_and_reject_boundary_or_norm_drift(self):
        q = dict(case_id="k",visual_tokens=40)
        row = dict(case_id="k",active=True,position=45,ce=.1,distance=.25,dot=3.,student_norm=2.,teacher_norm=2.)
        step = dict(case_id="k",loss=.225)
        validate(row,step,q,["k"],"align",.5)
        for change in (dict(dot=2.),dict(position=46),dict(active=False),dict(distance=.5),dict(ce=.11)):
            with self.assertRaises(ValueError):
                validate(dict(row,**change),step,q,["k"],"align",.5)
        with self.assertRaises(ValueError):
            validate(row,step,q,["k"],"plain",.5)


@unittest.skipUnless(torch is not None, "requires torch")
class TeacherGradient(unittest.TestCase):
    def test_same_and_orthogonal(self):
        student = torch.tensor([1.,0.],requires_grad=True)
        t = torch.tensor([0.,1.])
        self.assertEqual(cosine(student,student.detach())[0].item(),0.)
        extra,_ = cosine(student,t)
        self.assertEqual(extra.item(),1.)
        extra.backward()
        self.assertEqual(student.grad.tolist(),[0.,-1.])
        with self.assertRaises(ValueError):
            cosine(student,student)

    def test_only_previous_position_receives_auxiliary_gradient(self):
        labels = torch.tensor([[-100]*4+list(range(6))+[17,15]])
        processor = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda x,**kw:list(range(6)) if x==PLAIN else [17]))
        target = torch.zeros(2048)
        target[1] = 1.
        record = dict(case_id="k",visual_tokens=4,expected=20)
        report = dict(detail=[record],eligible=["k"])
        for arm in ("plain","align"):
            batch,capture,combine,logs = instrument(lambda *_:({"labels":labels},8),arm,
                                                    dict(weight=.5),report,{"k":target})
            batch(processor,record,None)
            x = torch.zeros(1,12,2048)
            x[0,:,0] = 1.
            x.requires_grad_()
            capture(None,(x,))
            out = combine(None,(),SimpleNamespace(loss=x.sum()*0.))
            out.loss.backward()
            self.assertEqual(logs[0]["position"],9)
            self.assertEqual(x.grad.nonzero().tolist(),[[0,9,1]] if arm=="align" else [])
            self.assertEqual(x.grad[0,9,1].item(),-.5 if arm=="align" else 0.)


if __name__=="__main__":
    unittest.main()
