"""Small counterexamples to equality, endpoint and routing shortcuts."""
from copy import deepcopy
import unittest

from build_triangle_v11 import design
from score_pixels_v11 import select_answer
from score_triangle_v11 import KEYS, evaluate, transfers


def answers(values):
    return {k:dict(observed=v,observed_unit="盒",correct=v==target) for k,v,target
            in zip(KEYS,values,(10,4,6,31,27,21),strict=True)}


class TriangleTest(unittest.TestCase):
    def test_every_chart_is_matched(self):
        cases = design()
        self.assertEqual(len(cases),192)
        for start in range(0,len(cases),6):
            group = cases[start:start+6]
            self.assertEqual(len({r["image_path"] for r in group}),1)
            self.assertEqual(tuple(r["role"] for r in group),KEYS)
            hl,hm,ml,h,m,l = [r["expected"] for r in group]
            self.assertEqual((hl,hm,ml),(h-l,h-m,m-l))
            self.assertTrue(all(not any(x.isdigit() for x in r["question"]) for r in group))

    def test_consistent_but_wrong(self):
        a = evaluate(answers([11,4,7,31,27,21]),10,"盒")
        self.assertEqual(a["state"],"consistent_wrong")
        self.assertTrue(a["reads_exact"] and a["program"]["correct"])
        self.assertFalse(a["sum"]["correct"])

    def test_two_kinds_of_cancellation(self):
        a = evaluate(answers([10,3,7,32,27,22]),10,"盒")
        self.assertTrue(a["read_cancellation"] and a["sum_cancellation"])
        self.assertEqual(a["state"],"consistent_wrong")

    def test_refuse_bad_unit_and_missing_operand(self):
        items = answers([10,4,6,31,27,21])
        self.assertEqual(evaluate(items,10,"盒")["state"],"all_correct")
        items["hm"].update(observed_unit="份",correct=False)
        items["l"].update(observed=None,correct=False)
        a = evaluate(items,10,"盒")
        self.assertEqual(a["state"],"invalid")
        self.assertIsNone(a["sum"]["observed"])
        self.assertIsNone(a["program"]["observed"])

    def test_no_inferred_fallback(self):
        model = dict(observed=9,observed_unit="盒")
        self.assertEqual(select_answer(model,dict(answer=None)),(9,"盒",False))
        for n in (0,-3):
            self.assertEqual(select_answer(model,dict(answer=n,unit="盒")),(9,"盒",False))
        empty = dict(observed=None,observed_unit="盒")
        self.assertEqual(select_answer(empty,dict(answer=4,unit="盒")),(None,"盒",False))
        self.assertEqual(select_answer(model,dict(answer=10,unit="件")),(9,"盒",False))
        self.assertEqual(select_answer(model,dict(answer=10,unit="盒")),(10,"盒",True))

    def test_gates_use_direct_answers_only(self):
        exact = evaluate(answers([10,4,6,31,27,21]),10,"盒")
        wrong = evaluate(answers([11,4,6,31,27,21]),10,"盒")
        items = [dict(value_labels=v,base=exact,mixed=deepcopy(wrong if not v else exact)) for v in (False,True)]
        result = transfers(items)
        self.assertTrue(wrong["sum"]["correct"] and wrong["program"]["correct"])
        self.assertFalse(result["axis"]["passed"])
        self.assertTrue(result["labels"]["passed"] and result["probes"]["passed"])


if __name__=="__main__":
    unittest.main()
