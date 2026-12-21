"""Regression tests for the same-image error partition."""
import json
import unittest

from audit_operands_v59 import DAY, diagnose


class OperandAudit(unittest.TestCase):
    def setUp(self):
        path = DAY / "replay-v57/scores/transfer.jsonl"
        self.cases = [json.loads(line) for line in path.read_bytes().splitlines()]
        self.group = {r["role"]: r for r in self.cases if r["scene"] == 1 and r["value_labels"]}

    def pair(self):
        return diagnose(self.cases, "replay")[0]

    def test_strict_partition(self):
        self.assertEqual(self.pair(), {"both": 48, "direct": 20, "hit": 20, "possible": 4, "outside": 24})

    def test_no_repeat(self):
        self.cases.append(self.group["h"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.pair()

    def test_missing_question(self):
        self.cases.remove(self.group["hl"])
        with self.assertRaisesRegex(ValueError, "missing"):
            self.pair()

    def test_mispaired(self):
        self.group["hl"]["operand_labels"].reverse()
        with self.assertRaisesRegex(ValueError, "labels"):
            self.pair()

    def test_wrong_read_excludes_two_pairs(self):
        self.group["h"]["outputs"]["replay"]["formatted"]["status"] = "wrong_unit"
        self.assertEqual(self.pair()["both"], 46)
        self.assertEqual(self.pair()["hit"], 18)
        self.assertEqual(self.pair()["direct"], 20)

    def test_type_and_unit_errors_not_arithmetic(self):
        record = self.group["hm"]["outputs"]["replay"]["formatted"]
        record.update(status="wrong_unit", unit_correct=False)
        self.assertEqual(self.pair()["other"], 1)
        record.update(status="invalid_type", unit_correct=True, observed=True)
        self.assertEqual(self.pair()["other"], 1)

    def test_wrong_number_not_necessarily_subtraction_error(self):
        record = self.group["hm"]["outputs"]["replay"]["formatted"]
        record.update(status="wrong_numeric", observed=self.group["hl"]["expected"])
        self.assertEqual(self.pair()["possible"], 5)
        record.update(observed=10000)
        self.assertEqual(self.pair()["outside"], 25)


if __name__ == "__main__":
    unittest.main()
