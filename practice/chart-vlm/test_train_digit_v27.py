"""Guards for final-token selection and the independent archive verifier."""
import math
import unittest

from profile_digit_v27 import summarize, PLAIN
from train_digit_v27 import preserve, reference_penalty, validate

try:
    import torch
except ImportError:
    torch = None


class TeacherTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(case_id="a",expected=192,tick_step=20),
                     dict(case_id="b",expected=38,tick_step=10)]
        self.answers = {"a":{"formatted":dict(status="correct",observed=192)},
                        "b":{"formatted":dict(status="wrong_unit",observed=38)}}
        self.tasks = {"a":dict(prefix=PLAIN+"19",input_tokens=415)}
        self.raw = dict(tasks=self.tasks,digits=list(range(10)),
                        records={"a":dict(top=2,peak=3.,logits=[0,0,3]+[0]*7)})

    def test_last_digit_and_unit(self):
        result = summarize(self.rows,self.answers,self.tasks,self.raw)
        self.assertEqual(result["protected"],["a"])
        self.assertEqual(result["detail"][0]["digit"],2)
        self.assertNotIn("logits",result["detail"][1])
        self.assertEqual(result["coverage"]["high"]["True"]["correct"],1)

    def test_no_hidden_extra_or_wrong_unit_scores(self):
        self.raw["records"]["b"] = self.raw["records"]["a"]
        with self.assertRaises(ValueError):
            summarize(self.rows,self.answers,self.tasks,self.raw)
        self.tasks["b"] = self.tasks["a"]
        with self.assertRaises(ValueError):
            summarize(self.rows,self.answers,self.tasks,self.raw)

    def test_native_mismatch_reported_without_filtering(self):
        self.raw["records"]["a"]["top"] = 12
        result = summarize(self.rows,self.answers,self.tasks,self.raw)
        self.assertEqual(result["mismatches"],["a"])
        self.assertEqual(result["protected"],["a"])


class DistillationTests(unittest.TestCase):
    def test_offset_invariance_and_direction(self):
        a, b = [0.]*10, [10.]+[0.]*9
        self.assertAlmostEqual(reference_penalty(a,[2.]*10,2),0)
        self.assertGreater(reference_penalty(a,b,2),0)
        self.assertNotAlmostEqual(reference_penalty(a,b,2),reference_penalty(b,a,2))
        self.assertTrue(math.isfinite(reference_penalty(a,[900.]+[0.]*9,2)))

    def test_offline_rejects_training_drift(self):
        target = dict(case_id="x",protect=True,digit=1,logits=[10.]+[0.]*9)
        plan = dict(weight=0.1,temperature=2.)
        penalty = reference_penalty([0.]*10,target["logits"],2.)
        log = dict(case_id="x",digit=1,position=9,eligible=True,active=True,ce=0.5,
                   logits=[0.]*10,penalty=penalty)
        step = dict(case_id="x",loss=0.5+penalty/10)
        validate(log,step,target,"digit",plan)
        for edit in (dict(active=False),dict(eligible=False),dict(penalty=0.),
                     dict(ce=0.1),dict(digit=9),dict(logits=[math.nan]*10)):
            with self.assertRaises(ValueError):
                validate({**log,**edit},step,target,"digit",plan)
        with self.assertRaises(ValueError):
            validate(log,step,target,"plain",plan)
        validate(dict(log,penalty=0.,active=False),dict(step,loss=0.5),target,"plain",plan)

    @unittest.skipUnless(torch is not None, "training environment")
    def test_student_gradient_and_temperature(self):
        student = torch.tensor([0.]*10,requires_grad=True)
        target = [0.,0.,5.]+[0.]*7
        loss = preserve(student,target,2.)
        self.assertAlmostEqual(loss.item(),reference_penalty(student.tolist(),target,2.),places=5)
        loss.backward()
        self.assertLess(student.grad[2].item(),0.)
        self.assertGreater(student.grad[1].item(),0.)
        self.assertAlmostEqual(student.grad.sum().item(),0.,places=5)


if __name__ == "__main__":
    unittest.main()
