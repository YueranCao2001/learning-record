"""Counterexamples for the v9 diagnostic, independent of model output files."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from build_operand_v9 import design, lines
from score_operand_v9 import ARMS, compact, pair, parse, summarize, transition
from score_dev import read_cases


class OperandTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        visual, text = design()
        cls.cases = {c["case_id"]: dict(c, answer_type="integer") for c in visual+text}
        cls.pred = {k: dict(output=json.dumps(dict(answer=c["expected"], unit=c["unit"])))
                    for k,c in cls.cases.items()}

    def test_same_prompt_and_pixels(self):
        for k,c in self.cases.items():
            if c["condition"] != "direct":
                continue
            given = self.cases[k+"-given"]
            self.assertEqual(given["question"], self.cases[c["series_id"]+"-text"]["question"])
            self.assertTrue(given["question"].endswith(c["question"]))
            self.assertEqual(given["image_path"], c["image_path"])
            self.assertEqual(c["operands"], [self.cases[k+s]["expected"] for s in ("-high","-low")])
            self.assertEqual(c["expected"], c["operands"][0]-c["operands"][1])

    def test_wrong_order_and_duplicate(self):
        with self.assertRaises(ValueError):
            parse(self.cases, dict(reversed(list(self.pred.items()))))
        with TemporaryDirectory() as d:
            f = Path(d)/"test.jsonl"
            f.write_bytes(lines([dict(case_id="a")]*2))
            with self.assertRaises(ValueError):
                read_cases(f)

    def test_strict_and_raw(self):
        key = next(iter(self.cases))
        wrong = dict(output=json.dumps(dict(answer=self.cases[key]["expected"], unit="wrong")))
        row = compact(parse(self.cases, self.pred | {key:wrong})[key])
        self.assertTrue(row["value_exact"] and row["raw_valid"])
        self.assertFalse(row["correct"] or row["unit_exact"])
        fenced = dict(output="```json\n"+self.pred[key]["output"]+"\n```")
        row = compact(parse(self.cases, self.pred | {key:fenced})[key])
        self.assertTrue(row["correct"])
        self.assertFalse(row["raw_valid"] or row["raw_correct"])

    def test_shared_text_and_cancelling_errors(self):
        key = next(iter(self.cases))
        pred = self.pred.copy()
        for suffix in ("", "-high", "-low"):
            c = self.cases[key+suffix]
            pred[key+suffix] = dict(output=json.dumps(dict(answer=c["expected"]+1, unit=c["unit"])))
        scores = dict(base=parse(self.cases, self.pred), local=parse(self.cases, pred))
        result = summarize(pair(self.cases, scores))
        for arm in ARMS:
            self.assertEqual(result[arm]["named"]["n"], 24)
            self.assertEqual(result[arm]["calc"]["n"], 24)
            self.assertEqual(result[arm]["visual"]["direct"]["n"], 48)
        s = result["local"]["visual"]
        self.assertEqual((s["program_correct"], s["both_read_exact"], s["cancellation"]), (48,47,1))
        self.assertEqual((s["both_exact"]["gained"],s["other"]["gained"]), (0,1))
        self.assertEqual(result["base_to_local"]["axis"]["direct"]["lost"], 1)

    def test_discordant_cells(self):
        a, b = dict(correct=True), dict(correct=False)
        self.assertEqual(transition([(a,b),(a,a),(b,b),(b,a),(b,a)]),
                         dict(n=5, kept=1, gained=2, lost=1, missed=1))
        self.assertEqual(sum(transition([]).values()), 0)


if __name__ == "__main__":
    unittest.main()
