"""CPU-only checks for a one-pass chart equation interface."""
import json
import unittest

from single_borrow_v33 import PUBLIC, assess, calculate, extract, summarize


QUESTION = "请算出「山谷」比「荷塘」多出的数量，单位为人。"


class TestSingle(unittest.TestCase):
    def test_result_uses_operands(self):
        for text in ("80-75=15","80-75=5","80-75=-5"):
            self.assertEqual(calculate(QUESTION,text),dict(answer=5,unit="人"))

    def test_abstention(self):
        self.assertIsNone(calculate(QUESTION.replace("荷塘","山谷"),"80-75=15"))
        self.assertIsNone(calculate(QUESTION+"解释","80-75=5"))
        for s in ("80 - 75 = 5","75-80=-5","80-0=80","80-80=0","08-7=1","80-75=5\n",
                  "80-75=5#","80/75=1","80-75=5+1","80-75="+"5"*1000,None):
            with self.subTest(response=s):
                self.assertIsNone(calculate(QUESTION,s))

    def test_strip_truth(self):
        q = dict(case_id="x",question=QUESTION,image_path="images/01.png",image_sha256="a"*64,
                 operands=[80,75],expected=5,unit="人",task="difference")
        cases,data = extract({"x":q,"r":dict(q,task="read",case_id="r",question="读取荷塘")})
        self.assertEqual(list(cases),["x"])
        self.assertEqual(set(json.loads(data)),set(PUBLIC))
        self.assertNotIn("operands",json.loads(data))

    def test_cancellation_and_abstention_count(self):
        q = dict(question=QUESTION,operands=[80,75],expected=5,answer_type="integer",unit="人")
        old = dict(strict=False,computed=True,both_reads=True)
        rows = []
        for n,ans in enumerate(["81-76=5","80-75=7","5"]):
            r = assess(q,ans,old)
            r["tokens"] = dict(direct=18,single=8,two=35)
            rows.append(dict(case_id=str(n),scene=1,eq=r))
        scores = summarize(rows,"eq")
        self.assertEqual([scores[k] for k in ("n","emitted","both","correct","coincidence")],[3,2,1,2,1])
        self.assertEqual(scores["vs_two"]["net"],-1)
        self.assertFalse(scores["reliable"])


if __name__=="__main__":
    unittest.main()
