"""Offline controls for the answer-prefix development diagnostic."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from prefix_metrics import changes, evaluate, first_digit
from score_dev import read_cases


DATA = Path(__file__).resolve().parent / "results/2026-12-14/v3-points/data"


class PrefixMetrics(unittest.TestCase):
    def setUp(self):
        self.cases = read_cases(DATA / "manifest.jsonl")
        self.probes = read_cases(DATA / "probes.jsonl")
        self.outputs = {k: json.dumps({"answer": r["expected"], "unit": r["unit"]})
                        for k, r in (self.cases | self.probes).items()}

    def score(self):
        with TemporaryDirectory() as directory:
            text = "".join(json.dumps({"case_id": k, "output": v}) + "\n" for k, v in self.outputs.items())
            (Path(directory) / "predictions.jsonl").write_text(text, encoding="utf-8")
            return evaluate(directory, self.cases, self.probes)

    def test_digit_is_local_to_answer(self):
        self.assertEqual(first_digit('{"unit":"4","answer":\n "82"}'), 8)
        self.assertEqual(first_digit('{"answer":0}'), 0)
        self.assertEqual(first_digit('{"answer": "40,"unit": "x"}'), 4)
        for sample in ('{"answer": null, "unit":"42"}', '{"answer": "a1"}', "42",
                       '{"answer": false, "answer": 7}', '{"other": 9}'):
            self.assertIsNone(first_digit(sample))

    def test_balanced_reference(self):
        _, summary = self.score()
        for group, size in (("all", 32), ("axis", 16), ("labelled", 16)):
            group_scores = summary[group]
            self.assertEqual(group_scores["both_probes_correct"], size)
            for kind in ("distractor", "target"):
                self.assertEqual(group_scores[kind]["both_correct"], size // 2)
            for task, count in (("difference", size), ("read", size * 2)):
                self.assertEqual(group_scores[task]["invalid"], 0)
                self.assertEqual(group_scores[task]["raw_schema_valid"], count)
                self.assertEqual(group_scores[task]["strict_correct"], count)

    def test_unclosed_numeric_string_only_scores_first_digit(self):
        key = "point-dev-01-00-low"
        self.outputs[key] = '{"answer": "40,"unit": "x"}'
        rows, summary = self.score()
        self.assertEqual(rows[key]["first_digit"], 4)
        self.assertIsNone(rows[key]["answer"])
        self.assertEqual(summary["axis"]["read"], {
            "total": 32, "first_digit_correct": 32, "answer_correct": 31, "unit_correct": 31,
            "strict_correct": 31, "raw_schema_valid": 31, "invalid": 1})
        self.assertEqual(summary["axis"]["both_probes_correct"], 15)

    def test_formatter_and_unit_are_separate(self):
        a, b = list(self.cases)[:2]
        self.outputs[a] = chr(96) * 3 + "json\n" + self.outputs[a] + "\n" + chr(96) * 3
        self.outputs[b] = json.dumps({"answer": str(self.cases[b]["expected"]), "unit": "wrong"})
        rows, summary = self.score()
        self.assertEqual(rows[a]["strict"], "correct")
        self.assertEqual(rows[b]["strict"], "wrong_unit")
        counts = summary["all"]["difference"]
        self.assertEqual((counts["answer_correct"], counts["unit_correct"], counts["raw_schema_valid"]),
                         (32, 31, 30))
        self.assertEqual(summary["axis"]["distractor"]["valid"], 7)

    def test_gains_losses_and_wrong_to_wrong(self):
        a, b, c = list(self.cases)[:3]
        probe = a + "-low"
        good = self.outputs[a]
        self.outputs[a] = self.outputs[c] = self.outputs[probe] = "{}"
        before, _ = self.score()
        self.outputs[a] = good
        self.outputs[c] = '{"answer": 3, "unit": "wrong"}'
        self.outputs[b] = "{}"
        self.outputs[probe] = json.dumps({"answer": 42, "unit": self.probes[probe]["unit"]})
        after, _ = self.score()
        diff = changes(before, after, self.cases, self.probes)
        self.assertEqual(diff["difference"]["gains"], [a])
        self.assertEqual(diff["difference"]["losses"], [b])
        self.assertEqual(diff["difference"]["affected_scenes"], ["point-dev-01"])
        self.assertEqual(diff["read"]["gains"], [probe])
        self.assertEqual(diff["read"]["affected_pairs"], [self.probes[probe]["pair_id"]])
        del after[a]
        with self.assertRaisesRegex(ValueError, "comparison IDs"):
            changes(before, after, self.cases, self.probes)

    def test_manifest_order_is_required(self):
        self.outputs = dict(reversed(self.outputs.items()))
        with self.assertRaisesRegex(ValueError, "manifest order"):
            self.score()


if __name__ == "__main__":
    unittest.main()
