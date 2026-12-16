"""CPU-only tests of the seen-chart diagnostic, independent of the v14 dev gate."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from build_ratio_v14 import design
from probe_ratio_v14 import LOCAL, REFERENCE, groups, load, read_run, summarize
from score_transfer_v6 import parse


def output(case, answer=None):
    return json.dumps(dict(answer=case["expected"] if answer is None else answer, unit=case["unit"]))


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = design()[0]["probe"]
        cls.rows = [dict(c, image_sha256=c["image_path"]) for c in rows]
        cls.cases = {r["case_id"]: r for r in cls.rows}

    def stats(self, changes, view="raw"):
        preds = {r["case_id"]: dict(output=changes.get(i, output(r))) for i, r in enumerate(self.rows)}
        scores = parse(self.cases, preds)
        rows = [dict(r, outputs={"local": scores[r["case_id"]]}) for r in self.rows]
        return summarize(groups(rows), "local", view)

    def test_repeated_values_and_invalid_pairs(self):
        result = self.stats({0: output(self.rows[0], 10), 3: output(self.rows[3], 9),
                             4: output(self.rows[4], 11), 5: output(self.rows[5], 11),
                             6: "oops", 7: "oops"})
        self.assertEqual(result["pairs"], dict(n=16, both=12, only_9=1, only_10=1, neither=2,
                                                both_9=1, both_10=1, same_answer=3))
        self.assertEqual(result["nine"]["correct"], 13)
        self.assertEqual(result["ten"]["correct"], 13)
        self.assertEqual(result["all"]["valid"], 62)
        self.assertEqual([result[t]["correct"] for t in ("other", "read", "highest")], [8, 16, 8])

    def test_unit_structure_and_formatter(self):
        changes = {0: '{"answer":9,"unit":null}', 1: f"```json\n{output(self.rows[1])}\n```",
                   32: '{"answer":9,"unit":null,"extra":0}', 56: '{"answer":42,"unit":null}'}
        raw = self.stats(changes)
        self.assertEqual(raw["pairs"]["neither"], 1)
        self.assertEqual(raw["nine"], dict(n=16, correct=15, valid=16, answer=16, unit=15))
        self.assertEqual(raw["other"]["valid"], 7)
        self.assertEqual(raw["highest"]["valid"], 7)
        self.assertEqual(self.stats(changes, "formatted")["pairs"]["only_10"], 1)

    def test_pair_integrity(self):
        for changes in (dict(image_sha256="wrong"), dict(expected=9), dict(case_id="wrong-10")):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "pair mismatch"):
                groups([self.rows[0], dict(self.rows[1], **changes)] + self.rows[2:])
        with self.assertRaisesRegex(ValueError, "shared tasks"):
            groups(self.rows[:-1] + [dict(self.rows[-1], task="read")])

    def test_run_receipt_and_grid(self):
        ref, adapter = load(REFERENCE), load(LOCAL)["artifact_sha256"]
        rec = dict(ref, cases=64, adapter_sha256=adapter, manifest_sha256="probe")
        preds = {k: dict(output=output(c), input_tokens=457, generated_tokens=21, image_grid_thw=[1, 30, 48])
                 for k, c in self.cases.items()}
        args = Path("probe/local"), self.cases, ref, adapter, Path("probe.jsonl")
        with patch("score_prompt_v10.load", return_value=rec), patch("score_prompt_v10.sha", return_value="probe"), \
                patch("score_prompt_v10.read_cases", return_value=preds):
            self.assertEqual(read_run(*args)[2]["n"], 64)
            preds[self.rows[0]["case_id"]]["image_grid_thw"] = [1, 32, 48]
            with self.assertRaisesRegex(ValueError, "grid"):
                read_run(*args)
            rec["adapter_sha256"] = {}
            with self.assertRaisesRegex(ValueError, "wrong model"):
                read_run(*args)
            rec["manifest_sha256"] = "other"
            with self.assertRaisesRegex(ValueError, "manifest"):
                read_run(*args)


if __name__ == "__main__":
    unittest.main()
