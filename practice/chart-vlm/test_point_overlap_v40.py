"""Synthetic overlap tests only."""
import unittest
from point_overlap_v40 import exposures,keys,restricted,summary


class OverlapTests(unittest.TestCase):
    def setUp(self):
        def question(k,right,**kw):
            return dict(case_id=k,value_labels=False,outputs={
                m:dict(formatted=dict(status="correct" if m in right else "wrong_numeric"))
                for m in ("base","vision")}, **kw)
        self.rows=[
            question("a",["vision"],task="read",read_label="A",expected=20),
            question("b",["base"],task="read",read_label="B",expected=20),
            question("c",["base","vision"],task="difference",operand_labels=["C","A"],operands=[23,20]),
        ]

    def test_exclusion(self):
        result=restricted(self.rows,{("A",20)})
        self.assertEqual(result["excluded"],["a","c"])
        self.assertEqual(result["metrics"]["probes"]["n"],1)
        self.assertEqual(result["metrics"]["probes"]["lost"],["b"])
        self.assertEqual(result["metrics"]["axis"]["n"],0)
        self.assertEqual(restricted(self.rows,{("C",23)})["excluded"],["c"])

    def test_exact_pair(self):
        self.assertEqual(restricted(self.rows,{("A",23)})["excluded"],[])
        self.assertEqual(keys(self.rows[2]),{("C",23),("A",20)})

    def test_recoverable(self):
        chart=dict(self.rows[0],source_group="g",values=[20,25,26,28,30])
        label=dict(self.rows[1],role="offset")
        vis,asked,num=exposures([chart,label],{"g":("bar","u",list("ABCDE"))})
        self.assertEqual(num,1)
        self.assertEqual(len(vis),5)
        self.assertEqual(asked,{("A",20)})
        self.assertNotIn(("B",20),vis)

    def test_unrecoverable(self):
        vis,asked,num=exposures(self.rows,{})
        self.assertFalse(vis)
        self.assertEqual(num,0)
        self.assertEqual(asked,{("A",20),("B",20),("C",23)})

    def test_changes(self):
        self.assertEqual(summary(self.rows),dict(n=3,base=2,vision=2,both=1,delta=0,gained=["a"],lost=["b"]))


if __name__=="__main__":
    unittest.main()
