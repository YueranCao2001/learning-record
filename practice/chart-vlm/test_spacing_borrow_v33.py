"""Exercise the arithmetic interface without dependencies, weights or labels."""
import unittest

from legacy_borrow_v33 import canonical
from spacing_borrow_v33 import analyze, answer, normalize


class TestSpacing(unittest.TestCase):
    q = "请算出「丰港」比「石门」多出的数量，单位为人。"

    def test_spacing(self):
        for text in ("20-10=9", "20 - 10 = 9", "20\t-\t10\t=9"):
            self.assertEqual(normalize(text),"20-10=9")
            self.assertEqual(answer(self.q,text),{"answer":10,"unit":"人"})

    def test_reject(self):
        for text in ("1 2 - 1 = 11","2 - 1 = 1\n"," 2-1=1","2-1=1 ","2-1=1+1","02-1=1",
                     "2-1= 1.0","2-0=2","1-1=0","1-2=-1","2-1=1 #","2-1="+"8"*65,None):
            with self.subTest(text=text):
                self.assertIsNone(answer(self.q,text))

    def test_original_wording(self):
        for question in ("按这张图，丰港比石门多了多少人？","看图回答，丰港的数量比石门多多少人？",
                         "根据图中的数据，丰港比石门多出多少人？"):
            self.assertEqual(canonical(question),self.q)
            self.assertEqual(answer(question,"20 - 10 = 10"),{"answer":10,"unit":"人"})

    def test_abstain(self):
        self.assertIsNone(answer("今天有多少人？","80 - 75 = 5"))
        self.assertIsNone(answer("根据图中的数据，石门比石门多出多少人？","80-75=5"))

    def test_wrong_operands(self):
        v = analyze(self.q,"21 - 11 = 10",[20,10],10,"人",False,True)
        self.assertTrue(v["correct"] and v["coincidence"])
        self.assertFalse(v["both"] or v["strict"])

    def test_strict_integrity(self):
        with self.assertRaises(ValueError):
            analyze(self.q,"20-10=9",[20,10],10,"人",False,True)


if __name__=="__main__":
    unittest.main()
