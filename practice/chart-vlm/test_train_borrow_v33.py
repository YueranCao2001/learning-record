"""Invariants for matched training, independent of torch and the model cache."""
import unittest
from train_borrow_v33 import expression, schedule, validate


class TrainBorrow(unittest.TestCase):
    def setUp(self):
        self.case = dict(case_id="first",task="difference",value_labels=True,operands=[105,98],
                         values=[98,100,105,82,79],indices=[2,0],expected=7)
        self.plan = dict(steps=6,epochs=2,seed=608,weight=.20)
        self.log = dict(case_id="first",tokens=19,aux_tokens=9,aux_label="105-98=7",
                        ce=.5,aux_ce=1.,loss=.7,gradient_norm_before_clip=1.7)

    def test_expression_from_chart(self):
        self.assertEqual(expression(self.case),"105-98=7")
        for mutation in (dict(operands=[98,105]),dict(expected=6),dict(indices=[0,2]),
                         dict(value_labels=False),dict(task="read"),dict(operands=[105.,98])):
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                expression(dict(self.case,**mutation))

    def test_same_pairs(self):
        cases = ["one","two","three"]
        pairs = list(schedule(cases,self.plan))
        self.assertEqual(pairs,list(schedule(cases,self.plan)))
        for epoch in [1,2]:
            self.assertCountEqual([q for e,q in pairs if e==epoch],cases)
        self.assertEqual(cases,["one","two","three"])
        with self.assertRaises(ValueError):
            list(schedule(cases[1:],self.plan))

    def test_objective(self):
        validate(self.log,self.case,"equation",self.plan)
        for mutation in (dict(case_id="second"),dict(aux_label="105-98=6"),dict(aux_tokens=0),
                         dict(loss=1.5),dict(gradient_norm_before_clip=float("nan")),dict(loss=float("inf"))):
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                validate(dict(self.log,**mutation),self.case,"equation",self.plan)

    def test_plain(self):
        plain = dict(self.log,aux_tokens=0,aux_label=None,aux_ce=0.,loss=.5)
        validate(plain,self.case,"plain",self.plan)
        with self.assertRaises(ValueError):
            validate(self.log,self.case,"plain",self.plan)
        with self.assertRaises(ValueError):
            validate(plain,self.case,"equation",self.plan)


if __name__=="__main__":
    unittest.main()
