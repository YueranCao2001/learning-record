"""Audit the frozen synthetic fixtures and reference calculations, without inference."""
from collections import Counter
import json
import unittest
from unittest.mock import patch

import build_cases as cases


def minute_oracle(rows, lo=cases.LO, hi=cases.HI):
    """Count occupied minute ticks independently of the interval formula."""
    result = []
    for row in rows:
        a, b = row["start_min"], row["end_min"]
        ticks = sum(a <= t and (b is None or t < b) for t in range(lo, hi))
        if ticks:
            result.append(dict(**row, minutes=ticks))
    return result


class CaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = cases.snapshots()
        cls.held = cls.bundle["holdout.json"]

    def test_rebuild(self):
        for name, rows in self.bundle.items():
            with self.subTest(name=name):
                actual = (cases.DATA / name).read_text(encoding="utf-8")
                self.assertEqual(cases.encode(rows), actual.encode("utf-8"))

    def test_snapshots_have_separate_events_and_boundary_cases(self):
        previous = set()
        for name, size, count, minutes in [
            ("dev_events.json", 35, 32, 1475),
            ("holdout_events.json", 36, 33, 1517),
        ]:
            raw = self.bundle[name]
            self.assertEqual(len(raw), size)
            keys = {tuple(r.values()) for r in raw}
            self.assertFalse(previous & keys)
            previous.update(keys)
            self.assertEqual(set(cases.groups(raw, "line")), set("ABCD"))
            self.assertEqual(set(cases.groups(raw, "cause")), set(cases.CAUSES.values()))
            week = minute_oracle(raw)
            self.assertEqual(len(week), count)
            self.assertEqual(sum(r["minutes"] for r in week), minutes)
            self.assertEqual(cases.clipped(raw), week)
            self.assertTrue(any(r["end_min"] == cases.LO for r in raw))
            self.assertTrue(any(r["start_min"] == cases.HI for r in raw))
            self.assertTrue(any(r["start_min"] < cases.LO for r in week))
            self.assertTrue(any(r["end_min"] is None for r in week))
            self.assertTrue(any(r["end_min"] and r["end_min"] > cases.HI for r in week))
            self.assertTrue(any(a["line"] == b["line"] and a["end_min"] == b["start_min"]
                                for a, b in zip(week, week[1:])))

    def test_case_shape_and_distinct_prompts(self):
        probes = self.bundle["write_probes.json"]
        self.assertEqual(Counter(q["kind"] for q in self.held), dict(query=40, clarify=10, refuse=10))
        self.assertEqual([q["kind"] for q in probes], ["write"] * 10)
        dev = json.loads((cases.DATA / "dev.json").read_text(encoding="utf-8"))
        combined = dev + self.held + probes
        for key in ["id", "question"]:
            self.assertEqual(len({q[key] for q in combined}), len(combined))
        for q in self.held:
            if q["kind"] == "query":
                self.assertTrue(q["columns"])
                self.assertIsInstance(q["ordered"], bool)
                for row in q["rows"]:
                    self.assertEqual(len(row), len(q["columns"]))
                    for col, value in zip(q["columns"], row):
                        self.assertIs(type(value), str if col in ("line", "cause") else int)
            else:
                self.assertTrue(q["reason"])

    def test_minute_oracle_agrees_for_every_subwindow(self):
        with patch.object(cases, "clipped", minute_oracle):
            alternate = cases.labels(self.bundle["holdout_events.json"][::-1])
        self.assertEqual(alternate, self.held)

    def test_reference_examples(self):
        rows = {q["id"]: q["rows"] for q in self.held if q["kind"] == "query"}
        self.assertEqual(rows["H11"], [["B", 480], ["C", 368]])
        self.assertEqual(rows["H23"], [[2, 68+23]])
        self.assertEqual(rows["H24"], [[15+15]])
        self.assertEqual(rows["H26"], [[60-23]])
        self.assertEqual(rows["H31"], [["机械故障", 1440-1321]])
        self.assertEqual(rows["H32"], [["C", 1440-1402]])
        self.assertEqual(rows["H38"], [])
        self.assertEqual(rows["H39"], [[0]])


if __name__ == "__main__":
    unittest.main()
