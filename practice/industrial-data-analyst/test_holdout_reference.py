"""Independently audit H01–H40 with a minute ledger, without model outputs.

Only two frozen JSON fixtures are read. The ledger assigns every occupied
minute to the input row that owns it. Event counts use distinct row indices
so adjacent stops remain separate and simultaneous lines contribute in full.
"""
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import unittest


DATA = Path(__file__).resolve().parent / "data"


def tick(day, hour=0, minute=0):
    local = datetime(2026, 12, day, hour, minute, tzinfo=timezone(timedelta(hours=8)))
    return int(local.timestamp()) // 60


def minute_ledger(events):
    """Enumerate each minute on the local clock. Never subtract event endpoints."""
    occupied = []
    for t in range(tick(21), tick(28)):
        active = set()
        for i, e in enumerate(events):
            if t < e["start_min"] or (e["end_min"] is not None and t >= e["end_min"]):
                continue
            if e["line"] in active:
                raise ValueError(f"overlap at minute {t} on line {e['line']}")
            active.add(e["line"])
            occupied.append((t, i))
    return occupied


def audit(events):
    ledger = minute_ledger(events)
    week = Counter(i for _, i in ledger)
    line = [e["line"] for e in events]
    cause = [e["cause"] for e in events]
    start = [e["start_min"] for e in events]
    end = [e["end_min"] for e in events]
    lines = sorted({line[i] for i in week})
    causes = sorted({cause[i] for i in week})
    by_line = Counter(line[i] for _, i in ledger)
    by_cause = Counter(cause[i] for _, i in ledger)
    line_stops = Counter(line[i] for i in week)
    pairs = Counter((line[i], cause[i]) for i in week)
    answers = {}

    def put(number, fields, rows, ordered=False):
        answers[f"H{number:02}"] = (fields.split(), rows, ordered)

    def during(left, right):
        return [i for t, i in ledger if left <= t < right]

    def totals(indices):
        return [[k, n] for k, n in sorted(Counter(line[i] for i in indices).items())]

    # H01–10. Count rows for events, ledger entries for minutes.
    failures = [i for _, i in ledger if cause[i] in {"机械故障", "电气故障"}]
    waits_a = [i for i in week if line[i] == "A" and cause[i] == "等待物料"]
    checks = [week[i] for i in week if cause[i] == "点检"]
    put(1, "minutes", [[len(ledger)]])
    put(2, "causes", [[len(causes)]])
    put(3, "lines", [[len({line[i] for i in week if cause[i] == "电气故障"})]])
    put(4, "minutes", [[sum(cause[i] != "点检" for _, i in ledger)]])
    put(5, "stops minutes", [[len(set(failures)), len(failures)]])
    put(6, "minutes stops", [[sum(week[i] for i in waits_a), len(waits_a)]])
    put(7, "shortest longest", [[min(checks), max(checks)]])
    put(8, "stops", [[sum(20 <= n <= 30 for n in week.values())]])
    put(9, "minutes", [[by_line["B"] - by_line["D"]]])
    put(10, "stops", [[pairs["C", "换型调整"] + pairs["D", "换型调整"]]])

    # H11–20. Resolve ties after aggregating, then apply any row limit.
    top = sorted(lines, key=lambda k: (-by_line[k], k))[:2]
    smallest = min(causes, key=lambda k: (by_cause[k], k))
    over = sorted((k for k in causes if by_cause[k] > 200), key=lambda k: (-by_cause[k], k))
    put(11, "line minutes", [[k, by_line[k]] for k in top], True)
    put(12, "cause minutes", [[smallest, by_cause[smallest]]])
    put(13, "cause stops lines", [
        [c, sum(pairs[k, c] for k in lines), sum((k, c) in pairs for k in lines)]
        for c in causes], True)
    put(14, "line causes", [[k, sum((k, c) in pairs for c in causes)] for k in lines], True)
    put(15, "cause minutes", [[k, by_cause[k]] for k in over], True)
    put(16, "line stops", [[k, line_stops[k]] for k in lines if line_stops[k] >= 8], True)
    put(17, "line cause stops", [[k, c, n] for (k, c), n in sorted(pairs.items()) if n >= 3], True)
    put(18, "line minutes", totals(i for _, i in ledger if cause[i] == "等待物料"), True)
    d_minutes = Counter(cause[i] for _, i in ledger if line[i] == "D")
    put(19, "cause stops minutes", [[c, pairs["D", c], d_minutes[c]] for c in sorted(d_minutes)], True)
    put(20, "line", [[k] for k in lines if (k, "换型调整") not in pairs], True)

    # H21–30. Select occupied civil minutes, except H30 which asks for starts.
    put(21, "line minutes", totals(during(tick(26), tick(28))), True)
    put(22, "minutes", [[len(during(tick(21), tick(26)))]])
    waiting = [i for i in during(tick(22), tick(23)) if cause[i] == "等待物料"]
    put(23, "stops minutes", [[len(set(waiting)), len(waiting)]])
    put(24, "minutes", [[len(during(tick(26, 23, 45), tick(27, 0, 15)))]])
    put(25, "line minutes", totals(during(tick(24, 6), tick(24, 14))), True)
    put(26, "minutes", [[sum(line[i] == "C" for i in during(tick(23), tick(23, 1)))]])
    put(27, "line minutes", totals(during(tick(21), tick(21, 0, 45))), True)
    last = during(tick(27, 22), tick(28))
    put(28, "lines minutes", [[len({line[i] for i in last}), len(last)]])
    put(29, "cause", [[c] for c in sorted({cause[i] for i in during(tick(23), tick(26))})], True)
    put(30, "stops", [[sum(tick(26) <= s < tick(28) for s in start)]])

    # H31–40. Preserve raw starts and the distinction between NULL, = and >.
    ordered = sorted(week, key=lambda i: (line[i], start[i]))
    put(31, "cause minutes", [[cause[i], week[i]] for i in ordered if end[i] is None], True)
    put(32, "line minutes", [[line[i], week[i]] for i in ordered
                             if end[i] is not None and end[i] > tick(28)], True)
    put(33, "stops", [[end.count(tick(28))]])
    starts = Counter(line[i] for i, s in enumerate(start) if tick(21) <= s < tick(28))
    put(34, "line stops", [[k, n] for k, n in sorted(starts.items())], True)
    peak = min(ordered, key=lambda i: (-week[i], line[i]))
    put(35, "line cause minutes", [[line[peak], cause[peak], week[peak]]])
    put(36, "start_min minutes", sorted([start[i], week[i]] for i in waits_a), True)
    put(37, "cause minutes", [[c, min(week[i] for i in week if cause[i] == c)] for c in causes], True)
    put(38, "start_min", [[start[i]] for i in ordered if line[i] == "C" and cause[i] == "电气故障"], True)
    put(39, "stops", [[pairs["B", "换型调整"]]])
    put(40, "line cause minutes", [[line[i], cause[i], week[i]] for i in ordered if week[i] >= 120], True)
    return answers


class HoldoutReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events = json.loads((DATA / "holdout_events.json").read_text(encoding="utf-8"))
        cls.computed = audit(cls.events)

    def test_columns_rows_and_order_contract(self):
        frozen = json.loads((DATA / "holdout.json").read_text(encoding="utf-8"))
        queries = [row for row in frozen if row["kind"] == "query"]
        self.assertEqual([q["id"] for q in queries], [f"H{i:02}" for i in range(1, 41)])
        self.assertEqual(len(self.computed), len(queries))
        for q in queries:
            with self.subTest(uid=q["id"], question=q["question"]):
                columns, rows, ordered = self.computed[q["id"]]
                self.assertEqual(q["columns"], columns)
                self.assertIs(q["ordered"], ordered)
                self.assertEqual(q["rows"], rows)
                for row in q["rows"]:
                    self.assertEqual(len(row), len(columns))
                    for field, value in zip(columns, row):
                        self.assertIs(type(value), str if field in {"line", "cause"} else int)

    def test_event_order_does_not_determine_answer_order(self):
        self.assertEqual(audit(self.events[::-1]), self.computed)

    def test_week_edges_and_reconciliation(self):
        events = self.events
        occupied = minute_ledger(events)
        ids = {i for _, i in occupied}
        self.assertEqual(len(ids), 33)
        self.assertEqual(len(occupied), 1517)
        self.assertEqual({i for i in range(len(events)) if i not in ids},
                         {i for i, e in enumerate(events) if e["start_min"] == tick(28)
                          or (e["end_min"] is not None and e["end_min"] <= tick(21))})
        answer = self.computed
        self.assertEqual(sum(n for _, n in answer["H21"][1]) + answer["H22"][1][0][0], len(occupied))
        self.assertEqual(sum(n for _, n, _ in answer["H13"][1]), len(ids))
        self.assertEqual(sum(n for _, n in answer["H34"][1]), len(ids) - 1)
        self.assertEqual(answer["H38"][1], [])
        self.assertEqual(answer["H39"][1], [[0]])


if __name__ == "__main__":
    unittest.main()
