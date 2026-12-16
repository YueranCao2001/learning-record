"""Isolate wording, correctness and bare-name recovery in a synthetic 2x2 test."""
import unittest
from wording_dual_v15 import PROMPTS, summarize


def sample():
    return [dict(split=split,source_id=str(i),wording=name,expected="A",image_sha256=str(i),
                 status="correct",answer_correct=True,bare_expected=False,text='{"answer":"A","unit":null}')
            for split,n in (("train",8),("dev",4)) for i in range(n) for name in PROMPTS]


class TestWording(unittest.TestCase):
    def test_raw_name_never_counts_as_strict(self):
        data = sample()
        data[1].update(status="invalid_json",text="A",bare_expected=True,answer_correct=False)
        data[5].update(status="wrong_label",text='{"answer":"B","unit":null}',answer_correct=False)
        report = summarize(data)
        counts = report["train"]["totals"]["original"]
        self.assertEqual(counts,dict(n=8,valid=7,strict=6,bare_expected=1,name_correct=7))
        self.assertEqual(report["train"]["changes"]["original_to_combined"]["gained"],["0","1"])
        self.assertEqual(report["dev"]["totals"]["original"]["strict"],4)

    def test_bad_counterpart(self):
        rows = sample()
        rows[-1]["image_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError,"image"):
            summarize(rows)
        with self.assertRaisesRegex(ValueError,"incomplete"):
            summarize(rows[:-1])


if __name__=="__main__":
    unittest.main()
