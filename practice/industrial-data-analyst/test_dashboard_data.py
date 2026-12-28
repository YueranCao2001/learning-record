"""Dashboard fixtures and minute-by-minute cross-checks on development data."""
import json
import unittest
from collections import Counter
from pathlib import Path

from dashboard_data import CAUSES, DAYS, LINES, build_dashboard
from demo import minute


EVENTS = json.loads((Path(__file__).parent / "data/dev_events.json").read_text(encoding="utf8"))
MONDAY = minute("2026-12-21 00:00")
NEXT_WEEK = MONDAY + 7 * 1440


def dashboard(events=EVENTS, first=DAYS[0], last=DAYS[-1], lines=LINES, causes=CAUSES):
    return build_dashboard(events, first, last, lines, causes)


def stop(start, end, line="A", cause="点检"):
    return dict(start_min=start, end_min=end, line=line, cause=cause)


class DashboardTests(unittest.TestCase):
    def test_week_reconciles_without_adding_daily_counts(self):
        d = dashboard()
        self.assertEqual((d["stops"], d["minutes"]), (32, 1475))
        self.assertEqual([(r["line"], r["minutes"], r["stops"]) for r in d["by_line"]],
                         [("A", 425, 8), ("B", 330, 10), ("C", 395, 7), ("D", 325, 7)])
        self.assertEqual([(r["cause"], r["minutes"], r["stops"]) for r in d["by_cause"]],
                         [("机械故障", 555, 8), ("等待物料", 425, 8), ("换型调整", 240, 7),
                          ("点检", 140, 7), ("电气故障", 115, 2)])
        self.assertEqual([r["minutes"] for r in d["daily"]], [230, 140, 325, 205, 170, 175, 230])
        self.assertEqual([r["stops"] for r in d["daily"]], [6, 5, 6, 4, 4, 5, 4])
        self.assertEqual(sum(r["stops"] for r in d["daily"]), 34)

    def test_window_boundaries_and_open_event(self):
        d = dashboard([stop(MONDAY - 80, MONDAY), stop(MONDAY, MONDAY + 1),
                       stop(NEXT_WEEK - 1, NEXT_WEEK + 20), stop(NEXT_WEEK, None, "B"),
                       stop(MONDAY - 1, MONDAY + 20, "B"), stop(NEXT_WEEK - 5, None, "C")])
        self.assertEqual((d["stops"], d["minutes"]), (4, 27))
        self.assertEqual([r["minutes"] for r in d["timeline"]], [20, 1, 5, 1])
        self.assertEqual(d["timeline"][0]["start"], "2026-12-21 00:00")
        self.assertEqual(d["timeline"][2]["end"], "2026-12-28 00:00")
        self.assertEqual(d["timeline"][-1]["end"], "2026-12-28 00:00")

    def test_cross_midnight_visible_once_on_timeline(self):
        d = dashboard(first=DAYS[4], last=DAYS[5], lines=["A"], causes=["等待物料"])
        self.assertEqual([r["minutes"] for r in d["daily"]], [30, 40])
        self.assertEqual(d["timeline"], [dict(line="A", cause="等待物料",
                         start="2026-12-25 23:30", end="2026-12-26 00:40", minutes=70)])
        self.assertEqual(d["stops"], 1)
        d = dashboard(first=DAYS[5], last=DAYS[5], lines=["A"], causes=["等待物料"])
        self.assertEqual(d["timeline"][0]["start"], "2026-12-26 00:00")
        self.assertEqual(d["minutes"], 40)

    def test_line_and_cause_values_bound_and_deduplicated(self):
        d = dashboard(lines=["C", "A", "C"], causes=["等待物料"])
        self.assertEqual(d, dashboard(lines=["A", "C"], causes=["等待物料"]))
        self.assertEqual((d["stops"], d["minutes"]), (3, 230))
        self.assertNotIn("等待物料", d["sql"])
        self.assertIn("等待物料", d["params"].values())
        self.assertEqual(d["fingerprint"], dashboard()["fingerprint"])

    def test_empty_selections_and_no_matching_rows(self):
        for filters in ({"lines": []}, {"causes": []}, {"events": []},
                        {"lines": ["B"], "causes": ["电气故障"]}):
            with self.subTest(filters=filters):
                d = dashboard(first=DAYS[0], last=DAYS[1], **filters)
                self.assertEqual((d["minutes"], d["stops"]), (0, 0))
                self.assertEqual(d["daily"], [dict(date=day, minutes=0, stops=0) for day in DAYS[:2]])
                for key in ("timeline", "by_line", "by_cause"):
                    self.assertEqual(d[key], [])

    def test_invalid_filter_or_reversed_window(self):
        for filters in ({"lines": ["E"]}, {"causes": ["其他"]}, {"lines": "AB"},
                        {"first": DAYS[2], "last": DAYS[1]}, {"last": "2026-12-28"}):
            with self.subTest(filters=filters), self.assertRaises(ValueError):
                dashboard(**filters)

    def test_adjacent_allowed_but_overlap_rejected_before_filtering(self):
        first = stop(MONDAY, MONDAY + 5)
        adjacent = stop(MONDAY + 5, MONDAY + 6)
        self.assertEqual(dashboard([adjacent, first])["stops"], 2)
        for bad in (stop(MONDAY, None), stop(MONDAY+4, MONDAY+6), stop(MONDAY, MONDAY)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                dashboard([first, bad], lines=["C"])

    def test_row_budget_rejects_partial_totals(self):
        events = [stop(MONDAY+i, MONDAY+i+1) for i in range(101)]
        self.assertEqual(dashboard(events[:-1])["stops"], 100)
        with self.assertRaisesRegex(ValueError, "budget"):
            dashboard(events)

    def test_every_contiguous_date_range_against_minute_ticks(self):
        # Independent oracle: each (event id, day) maps to a count of occupied ticks.
        ticks = Counter()
        for i, event in enumerate(EVENTS):
            stop_at = event["end_min"] if event["end_min"] is not None else NEXT_WEEK
            for tick in range(event["start_min"], stop_at):
                if MONDAY <= tick < NEXT_WEEK:
                    ticks[i, (tick-MONDAY)//1440] += 1
        for a, first in enumerate(DAYS):
            for b in range(a, len(DAYS)):
                with self.subTest(first=first, last=DAYS[b]):
                    d = dashboard(first=first, last=DAYS[b])
                    selected = [(i, n) for (i, day), n in ticks.items() if a <= day <= b]
                    self.assertEqual(d["minutes"], sum(n for _, n in selected))
                    self.assertEqual(d["stops"], len({i for i, _ in selected}))
                    self.assertEqual(len(d["timeline"]), d["stops"])
                    for key in ("by_line", "by_cause"):
                        self.assertEqual(sum(row["stops"] for row in d[key]), d["stops"])
                    for row in d["timeline"]:
                        self.assertEqual(minute(row["end"])-minute(row["start"]), row["minutes"])


if __name__ == "__main__":
    unittest.main()
