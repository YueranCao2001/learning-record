"""Check the three prompt arms, fallbacks, arithmetic accounting and no-image comparison."""

from copy import deepcopy
import json
import unittest

from check_operand_text import analyze, pairs
from operand_inputs import MODES, MODELS, PROJECT, operands_from_predictions, question, requested
from score_operand_dev import read_cases, score, scored, verify, verify_protocol


ARCHIVE = PROJECT / "results/2026-12-15/operands"


class OperandEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.weights, cls.baseline, cls.prompts = verify_protocol(ARCHIVE / "prompts.jsonl")

    def test_assistance_changes_only_the_leading_sentence(self):
        for k, c in self.cases.items():
            r = self.prompts[k]
            self.assertEqual(r["original"], c["question"])
            self.assertNotIn(c["expected"], c["operands"])
            self.assertEqual(r["given"].split("\n", 1)[1], c["question"])
            expected = r["given"]
            for label, number in zip(c["operand_labels"], c["operands"], strict=True):
                left = "『" + label + "』"
                expected = expected.replace(left + f"（{number}{c['unit']}）", left, 1)
            self.assertEqual(expected, r["names"])
            self.assertNotIn(str(c["expected"]) + c["unit"], r["names"])
            for m in MODELS:
                readings = r["readings"][m]
                if readings is None:
                    self.assertIsNone(r["self_read"][m])
                else:
                    self.assertEqual(r["self_read"][m], question(c["operand_labels"], c["unit"], r["original"], readings))

    def test_wrong_readings_remain_in_order(self):
        rows = {k: dict(answer=v, unit="X", strict="wrong_numeric") for k, v in (("a-high", 3), ("a-low", 7))}
        self.assertEqual(operands_from_predictions(rows, "a", "X"), [3, 7])
        self.assertIsNone(operands_from_predictions(rows, "a", "Y"))
        for value in (True, None, "7"):
            rows["a-low"]["answer"] = value
            self.assertIsNone(operands_from_predictions(rows, "a", "X"))

    def test_blocked_is_a_miss_and_not_a_fake_answer(self):
        sample = next(iter(self.cases.values()))
        self.assertEqual(scored(None, sample), dict(answer=None, unit=None, strict="invalid_upstream", raw="not_run"))
        self.assertNotEqual(scored({"output": "broken"}, sample)["strict"], "invalid_upstream")
        for model in MODELS:
            blocked = set(self.cases) - set(requested(self.prompts, model, "self_read"))
            self.assertEqual(len(blocked), 0 if model == "base" else 3)
            self.assertTrue(all(not self.cases[k]["value_labels"] for k in blocked))

    def test_text_pair_rejects_a_target_move(self):
        self.assertEqual(len(pairs(self.cases, self.prompts)), 16)
        bad = deepcopy(self.cases)
        bad["point-dev-03-01"]["values"][1] += 1
        with self.assertRaises(ValueError):
            pairs(bad, self.prompts)

    def test_reject_wrong_condition(self):
        with self.assertRaises(ValueError):
            verify(ARCHIVE / "run/base/names", "base", "given", False, self.prompts, self.baseline["base"],
                   self.weights)

    def test_replay_and_denominators(self):
        data = score(ARCHIVE)
        for name, content in data.items():
            self.assertEqual(content, (ARCHIVE / "scores" / name).read_bytes())
        runs = json.loads(data["summary.json"])["runs"]
        self.assertEqual(sum(v["generated"] for v in runs.values()), 282)
        self.assertEqual(sum(sum(v["repeated_exact"].values()) for v in runs.values()), 96)
        for model, run in runs.items():
            self.assertEqual(run["identical_prompt_checks"], 16)
            self.assertFalse(any(run["missing_eos"].values()))
            totals = run["scores"]
            for mode in MODES:
                for group, total in (("axis", 16), ("labelled", 16), ("all", 32)):
                    s = totals[mode][group]
                    self.assertEqual(total, s["total"])
                    self.assertEqual(total, s["strict_correct"] + s["invalid"] + s["wrong_unit"] + s["wrong_numeric"])
            changes = json.loads(data[model + "-changes.json"])
            for key, parts in changes.items():
                a, b = key.split("_to_")
                for g, d in parts.items():
                    self.assertEqual(len(d["gains"]) - len(d["losses"]),
                                     totals[b][g]["strict_correct"] - totals[a][g]["strict_correct"])
                    self.assertFalse(set(d["gains"]) & set(d["losses"]))

    def test_success_can_come_from_two_wrong_readings(self):
        for model in MODELS:
            table = read_cases(ARCHIVE / "scores" / (model + "-charts.jsonl"))
            for k, row in table.items():
                if row["readings"] is None:
                    self.assertIsNone(row["derived"])
                    self.assertIsNone(row["matches_derivation"])
                    self.assertFalse(row["cancellation"])
                else:
                    a, b = row["readings"]
                    x, y = self.cases[k]["operands"]
                    self.assertEqual(row["cancellation"], a - x == b - y != 0)
            self.assertFalse(table["point-dev-05-00"]["reads_match_truth"])
            self.assertTrue(table["point-dev-05-00"]["cancellation"])

    def test_no_image_replay(self):
        folder = ARCHIVE / "text"
        content = analyze(folder, ARCHIVE / "prompts.jsonl")
        self.assertEqual(content, (folder / "summary.json").read_bytes())
        for model, report in json.loads(content)["models"].items():
            self.assertEqual(report["unique_texts"], 16)
            self.assertEqual(report["visual_repeats"], 4)
            self.assertEqual(sorted(k for r in report["rows"] for k in r["ids"]), sorted(self.cases))


if __name__ == "__main__":
    unittest.main()
