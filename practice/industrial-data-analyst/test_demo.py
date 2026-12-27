"""用手算期望值核对固定 SQL 的统计口径。"""

import unittest

from demo import END, EVENTS, START, report


class DowntimeTests(unittest.TestCase):
    def test_reference_totals_and_leading_causes(self):
        totals, causes = report()
        self.assertEqual(len(EVENTS), 11)
        self.assertEqual(totals, [("A", 180, 2), ("C", 135, 3), ("B", 95, 4)])
        self.assertEqual(causes, [("机械故障", 120), ("换型调整", 60)])

    def test_touching_window_does_not_count(self):
        self.assertEqual(report([
            ("A", "点检", "2026-12-20 23:00", START),
            ("A", "点检", END, "2026-12-28 01:00"),
        ]), ([], []))

    def test_span_and_open_end(self):
        totals, _ = report([
            ("A", "点检", "2026-12-19 00:00", "2026-12-28 01:00"),
            ("B", "故障", "2026-12-27 22:30", None),
        ])
        self.assertEqual(totals, [("A", 7 * 24 * 60, 1), ("B", 90, 1)])

    def test_adjacent_stops_sum_by_cause_even_out_of_order(self):
        totals, causes = report([
            ("A", "点检", "2026-12-21 00:15", "2026-12-21 00:30"),
            ("A", "点检", START, "2026-12-21 00:15"),
        ])
        self.assertEqual(totals, [("A", 30, 2)])
        self.assertEqual(causes, [("点检", 30)])

    def test_reject_overlapping_stops_including_unfinished(self):
        for end in (END, None):
            with self.subTest(end=end), self.assertRaisesRegex(ValueError, "重叠"):
                report([("A", "点检", START, end), ("A", "故障", "2026-12-22 00:00", END)])

    def test_reject_nonpositive_duration(self):
        for end in (START, "2026-12-20 23:59"):
            with self.subTest(end=end), self.assertRaisesRegex(ValueError, "时长必须为正"):
                report([("B", "故障", START, end)])


if __name__ == "__main__":
    unittest.main()
