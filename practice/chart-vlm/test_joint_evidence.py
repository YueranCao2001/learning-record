"""Regression checks on frozen free responses, cross-checked against the previous panel."""
import unittest

from make_joint_view import answers
from run_digit_shift import read_rows, load_json
from run_joint_answer import ARMS, ROOT
from score_joint_answer import original_panel, score

JOINT = ROOT.parent / "joint-answer"


class JointEvidence(unittest.TestCase):
    def test_replay(self):
        self.assertEqual(score(JOINT, True), dict(base=False, unit=False))
        report = load_json(JOINT / "scores/summary.json")
        self.assertTrue(report["equal_prompt_lengths"])
        self.assertEqual(len(report["different_tokens"]), 4)
        self.assertTrue(all("/plain/" in k for k in report["different_tokens"]))

    def test_original_panel(self):
        dev = original_panel()
        for arm in ARMS:
            for data, expected in ((dev, [10, 8]), ([r for r in dev if not r["labels"]], [4, 2])):
                self.assertEqual([sum(r[arm][k] for r in data) for k in ("direct_ok", "computed_ok")], expected)

    def test_legacy_cases_and_new_claims(self):
        for arm, hits in zip(ARMS, (1, 2)):
            old = read_rows(ROOT.parent / "operand-labels/scores" / (arm + "-questions.jsonl"))
            expected = {r["case_id"] for r in old if r["both"] != r["truth"]}
            missed = read_rows(JOINT / "scores" / (arm + "-misses.jsonl"))
            self.assertEqual({r["case_id"] for r in missed}, expected)
            self.assertEqual(len(missed), 10)
            self.assertTrue(all(answers(r)[1] == r["truth"] for r in missed))
            both = read_rows(JOINT / "scores" / (arm + "-both-questions.jsonl"))
            self.assertEqual(sum(r["answer_first"]["correct"] for r in both), 17)
            self.assertEqual(sum(r["answer_first"]["reads_correct"] for r in both), 24)
            self.assertEqual(sum(r["reads_first"]["all_correct"] for r in both), 24)
            plain = read_rows(JOINT / "scores" / (arm + "-plain-questions.jsonl"))
            self.assertEqual(sum(r["reads_first"]["correct"] for r in plain), hits)
            self.assertTrue(all(r["reads_first"]["consistent"] and
                                not r["reads_first"]["reads_correct"] for r in plain))
            self.assertEqual(sum(r["separate"]["computed"] == r["truth"][2] for r in plain), 10)
            self.assertEqual(sum(r["separate"]["computed"] is None for r in plain), 1)


if __name__ == "__main__":
    unittest.main()
