"""CPU-only tests of the auxiliary-prompt diagnostic, including failures."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import inspect_equation_v33 as eq


def example(text,right=False):
    case = dict(operands=[105,98],expected=7)
    direct = dict(raw=dict(status="wrong"),formatted=dict(status="correct" if right else "wrong"))
    return eq.evaluate(case,text,direct)


class EquationTests(unittest.TestCase):
    def test_exact_syntax(self):
        valid = example("105-98=7")
        self.assertEqual([valid[k] for k in ("a","b","c")],[105,98,7])
        self.assertTrue(valid["all_correct"])
        for text in ("","105-98=7\n"," 105-98=7","105 -98=7","105-98=7人","105−98=7",
                     "１０５-98=7","105-98=07","0105-98=7","105-98=+7","105-98=7.0",
                     "105-98=7=7",'{"answer":7}',"105-98=7。","0-0=-0"):
            with self.subTest(text=text):
                row = example(text)
                self.assertEqual(row["output"],text)
                self.assertFalse(any(row[k] for k in eq.FLAGS))
                self.assertIsNone(row["program"])

    def test_wrong_answers_are_separate(self):
        reverse = example("98-105=-7")
        self.assertTrue(reverse["consistent"])
        self.assertFalse(reverse["both"])
        wrong_sum = example("105-98=17")
        self.assertTrue(wrong_sum["both"])
        self.assertTrue(wrong_sum["program_with_both"])
        self.assertFalse(wrong_sum["consistent"])
        cancel = example("125-118=7")
        self.assertTrue(cancel["program_correct"])
        self.assertTrue(cancel["c_correct"])
        self.assertFalse(cancel["program_with_both"])
        self.assertFalse(cancel["all_correct"])
        self.assertTrue(example("105-99=7")["high_correct"])
        self.assertTrue(example("104-98=7")["low_correct"])

    def test_conditional_denominators_and_changes(self):
        rows = [dict(case_id=str(i),models={"m":example(x,i in (1,3))}) for i,x in enumerate(
                ("105-98=7","105-98=17","125-118=7","bad","104-98=0"))]
        d = eq.tally(rows,"m")
        self.assertEqual((d["n"],d["formatted"],d["both"],d["consistent"],d["all_correct"]),(5,4,2,2,1))
        self.assertEqual(d["arithmetic_given_both"],dict(n=2,correct=1,rate=.5))
        self.assertEqual((d["grounded_ceiling"],d["program_correct"],d["program_correct_wrong_operands"]),
                         (2,3,1))
        self.assertEqual(d["oracle_c_repair_only_if_both"],3)
        self.assertEqual(d["comparisons"]["c_correct"]["gained_ids"],["0","2"])
        self.assertEqual(d["comparisons"]["c_correct"]["lost_ids"],["1","3"])
        self.assertIsNone(eq.tally(rows[2:],"m")["arithmetic_given_both"]["rate"])
        with self.assertRaises(ValueError):
            eq.tally(rows+rows[:1],"m")

    def test_dispatch_preserves_runner_arguments(self):
        for snapshot in (["--model-snapshot","offline"],["--model-snapshot=offline"]):
            args = ["script",*snapshot,"--manifest","x","--adapter","y","--output","z"]
            runner = SimpleNamespace(SYSTEM_PROMPT="json",main=Mock(return_value=1))
            with patch.dict(sys.modules,{"run_baseline":runner}),patch.object(sys,"argv",args.copy()):
                self.assertEqual(eq.main(),1)
                self.assertEqual(sys.argv,args)
                self.assertEqual(runner.SYSTEM_PROMPT,eq.AUX)
                runner.main.assert_called_once_with()

    def test_run_alignment(self):
        ref = dict(generation=dict(system_prompt="json"))
        def fake(folder,cases,settings,adapter,path):
            self.assertEqual(settings["generation"]["system_prompt"],eq.AUX)
            self.assertEqual(adapter,folder.name)
            return cases,dict(k=5 if folder.name=="equation" else 4),dict(predictions="sha")
        with patch.object(eq,"read_run",side_effect=fake),patch.object(eq,"read_cases",return_value={"k":{}}), \
             patch.object(eq,"sha",return_value="sha"),patch.object(eq,"load",return_value=ref):
            with self.assertRaisesRegex(ValueError,"unpaired token lengths"):
                eq.runs(Path("x"),"equations",{"k":{}},{m:m for m in eq.ARMS},Path("probe"))


if __name__=="__main__":
    unittest.main()
