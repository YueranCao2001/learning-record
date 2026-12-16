"""Offline fixtures from v13, relabelled solely to exercise v14 diagnostics."""
import unittest

from build_short_contrast import P, lines, read
from contrasts_v14 import ARMS, summarize


def fixture():
    rows = read(P/"results/2026-12-16/origin-v13/scores/dev.jsonl")
    for row in rows:
        outputs = row["outputs"]
        outputs["control"] = outputs.pop("both")
        outputs["balanced"] = outputs.pop("restart")
    return rows


class ContrastTests(unittest.TestCase):
    def test_groups(self):
        rows = fixture()
        report = summarize(lines(rows))
        self.assertEqual(report, summarize(reversed(rows)))
        groups = report["groups"]
        for name, n, counts in (
            ("nine", 2, (0, 0, 2, 0)), ("ten", 2, (2, 2, 1, 2)),
            ("other", 8, (8, 8, 8, 8)), ("read", 8, (6, 7, 7, 7)),
            ("highest", 4, (4, 4, 4, 3)), ("probes", 24, (16, 15, 18, 16)),
        ):
            self.assertEqual(groups[name]["n"], n)
            self.assertEqual(groups[name]["correct"], dict(zip(ARMS, counts)))
        self.assertEqual(set(groups["ten"]["pairs"]), {"v3-dev-01", "v3-dev-06"})
        self.assertEqual(groups["ten"]["complete_pairs"]["control"], 1)
        self.assertEqual(groups["nine"]["complete_pairs"]["control"], 1)

    def test_both_colours_required(self):
        rows = fixture()
        outputs = next(r["outputs"] for r in rows if r["case_id"] == "v3-dev-05-b")
        outputs["control"] = outputs["local"]
        nine = summarize(rows)["groups"]["nine"]
        self.assertEqual(nine["correct"]["control"], 1)
        self.assertEqual(nine["complete_pairs"]["control"], 0)
        self.assertEqual(nine["pairs"]["v3-dev-05"]["case_ids"], ["v3-dev-05-a", "v3-dev-05-b"])

    def test_changes(self):
        rows = fixture()
        rows[1]["outputs"]["control"]["raw"] = "invalid_json"
        changes = summarize(rows)["changes"]
        first = changes["local_to_control"]
        self.assertEqual(first["main"]["gained"], ["v3-dev-05-a", "v3-dev-05-b"])
        self.assertEqual(first["main"]["lost"], ["v3-dev-01-a"])
        self.assertEqual(first["main"]["raw_only"], ["v3-dev-01-b"])
        self.assertEqual(first["probes"]["wrong_to_wrong"], ["v3-dev-03-a-low", "v3-dev-03-b-low"])
        self.assertEqual(changes["local_to_balanced"]["main"]["changed"], ["v3-dev-12-a"])
        self.assertEqual(changes["control_to_balanced"]["main"]["gained"], ["v3-dev-01-a"])
        for comparison in changes.values():
            for part in comparison.values():
                self.assertCountEqual(part["changed"], part["gained"] + part["lost"] + part["wrong_to_wrong"])

    def test_invalid_rows(self):
        rows = fixture()
        for bad in (rows[:-1], rows + rows[:1], rows[:-1] + rows[:1]):
            with self.assertRaises(ValueError):
                summarize(bad)
        for key, value in (("expected", 9), ("pair_id", "v3-dev-05"), ("task", "read"),
                           ("probe", True), ("unit", None), ("case_id", "unknown")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize([dict(rows[0], **{key: value})] + rows[1:])
        rows[0]["outputs"]["control"]["strict"] = "correct"
        with self.assertRaisesRegex(ValueError, "strict mismatch"):
            summarize(rows)
        del rows[0]["outputs"]["control"]
        with self.assertRaisesRegex(ValueError, "dev arms"):
            summarize(rows)


if __name__ == "__main__":
    unittest.main()
