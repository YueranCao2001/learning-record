"""Use v14 archived outputs as fixtures, never as v15 observations."""
import unittest

import audit_dual_v15 as audit
from build_ratio_v14 import read


def fixture():
    rows = read(audit.V14/"scores/seen.jsonl")
    for row in rows:
        out = row["outputs"]
        out["repeat"] = out.pop("base")
        out["dual"] = out.pop("control")
    return rows


class AuditTests(unittest.TestCase):
    def test_reference_views_and_role_swaps(self):
        rows = fixture()
        report = audit.summarize(rows)
        self.assertEqual(report, audit.summarize(reversed(rows)))
        self.assertEqual(report["views"]["local"], dict(both=7, axis_only=9, labels_only=23, neither=9))
        self.assertEqual(report["views"]["balanced"]["both"], 12)
        matrix = report["transitions"]["local_to_balanced"]
        self.assertEqual(matrix["labels_only"]["axis_only"], ["07-hm", "07-ml"])
        self.assertEqual(len(matrix["labels_only"]["both"]), 6)
        for role, truth in (("hm", 7), ("ml", 5)):
            row = report["scene07"][role]
            self.assertEqual(row["expected"], truth)
            self.assertEqual(row["answers"]["local"], dict(axis=truth+1, labels=truth, state="labels_only"))
            self.assertEqual(row["answers"]["balanced"], dict(axis=truth, labels=truth-1, state="axis_only"))

    def test_every_role_partitioned_once_per_comparison(self):
        report = audit.summarize(fixture())
        self.assertEqual(len(report["transitions"]), 6)
        for name, matrix in report["transitions"].items():
            a, b = name.split("_to_")
            flat = [key for row in matrix.values() for ids in row.values() for key in ids]
            self.assertEqual(len(flat), 48)
            self.assertEqual(len(set(flat)), 48)
            for s in audit.STATES:
                self.assertEqual(sum(len(matrix[s][t]) for t in audit.STATES), report["views"][a][s])
                self.assertEqual(sum(len(matrix[t][s]) for t in audit.STATES), report["views"][b][s])
            self.assertEqual(report["comparisons"][name]["probes"]["n"], 96)

    def test_wrong_unit_not_counted_as_correct(self):
        rows = fixture()
        row = next(r for r in rows if r["case_id"] == "triangle-v12-07-b-hm")
        out = row["outputs"]["local"]
        out["observed_unit"] = "?"
        with self.assertRaisesRegex(ValueError, "incorrect success"):
            audit.summarize(rows)
        out.update(status="wrong_unit", correct=False, unit_exact=False)
        report = audit.summarize(rows)
        self.assertEqual(report["scene07"]["hm"]["answers"]["local"]["state"], "neither")

    def test_mismatched_or_duplicate_role_rejected(self):
        for key, value in (("role", "ml"), ("role", "invalid"), ("expected", 99), ("unit", "?")):
            rows = fixture()
            row = next(r for r in rows if r["case_id"] == "triangle-v12-07-b-hm")
            row[key] = value
            with self.assertRaisesRegex(ValueError, "duplicate view|mismatched views"):
                audit.summarize(rows)
        with self.assertRaisesRegex(ValueError, "96 differences"):
            audit.summarize(fixture()[1:])


if __name__ == "__main__":
    unittest.main()
