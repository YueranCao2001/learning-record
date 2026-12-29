"""Test the time parser without model outputs or access to the new acceptance set."""
import unittest

from time_scope import parse_point, window


MONDAY = 29963040
WEEK_END = 29973120


def stamp(day, h=0, m=0):
    return MONDAY + (day-21)*1440 + h*60 + m


class TimeScopeTests(unittest.TestCase):
    def assert_window(self, query, lo, hi):
        a, b, quote = window(query)
        self.assertEqual((a, b), (lo, hi), query)
        self.assertIn(quote, query)
        if (a, b) != (MONDAY, WEEK_END):
            self.assertTrue(quote)

    def test_unrelated_numbers_do_not_become_dates(self):
        for q in ("本周四条线", "本周一共有几次停机", "低于 1 小时", "本周单次达到两小时",
                  "时长在20-30分钟之间", "本周四次以上", "本周一小时以上", "本周每条线"):
            with self.subTest(q=q):
                self.assertEqual(window(q), (MONDAY, WEEK_END, ""))

    def test_unchanged_phrase_after_normalization(self):
        quote = "１２ 月 ２５ 日 ０６：３０ ～ １４：００"
        self.assertEqual(window("只看 " + quote + " 之间的事件"),
                         (stamp(25, 6, 30), stamp(25, 14), quote))

    def test_contiguous_days_include_last_calendar_day(self):
        for d in range(21, 28):
            for last in range(d, 28):
                with self.subTest(first=d, last=last):
                    self.assert_window(f"12 月 {d} 至 {last} 日", stamp(d), stamp(last+1))

    def test_weekdays_and_abbreviated_ranges(self):
        for q in ("12 月 26 和 27 日", "26日、27日", "周六或周日", "周六日", "周末"):
            self.assert_window(q, stamp(26), WEEK_END)
        self.assert_window("本周一至周五全天", MONDAY, stamp(26))
        self.assert_window("2026年十二月二十三号", stamp(23), stamp(24))
        self.assert_window("周日全天", stamp(27), WEEK_END)

    def test_short_intervals_and_midnight(self):
        for q in ("12 月 26 日 23:45 到次日 00:15", "周六晚上十一点四十五分到周日凌晨零点一刻",
                  "2026-12-26 23:45 到 2026-12-27 00:15", "26日23时45分至次日0时15分"):
            self.assert_window(q, stamp(26, 23, 45), stamp(27, 0, 15))
        self.assert_window("12 月 27 日 22 点到周末结束", stamp(27, 22), WEEK_END)
        self.assert_window("12月23日零点至01:00", stamp(23), stamp(23, 1))
        self.assert_window("12月24日早班（06:00 至 14:00）", stamp(24, 6), stamp(24, 14))
        self.assert_window("星期四下午两点到四点半", stamp(24, 14), stamp(24, 16, 30))
        self.assert_window("12/25 20:00-24:00", stamp(25, 20), stamp(26))

    def test_head_tail_durations_and_boundaries(self):
        for q in ("本周前 45 分钟", "这周开始后的前四十五分钟", "周初45分钟"):
            self.assert_window(q, MONDAY, MONDAY+45)
        self.assert_window("本周最后半小时", WEEK_END-30, WEEK_END)
        self.assert_window("本周最后一天", stamp(27), WEEK_END)
        self.assert_window("周四的首个小时", stamp(24), stamp(24, 1))
        self.assert_window("本周第一个小时（12月21日00:00到01:00）", MONDAY, MONDAY+60)
        self.assert_window("本周起点至周二零点", MONDAY, stamp(22))

    def test_points_are_not_day_queries(self):
        for text, value in [("12月28日零点的记录", WEEK_END), ("周四 11:30 开始", stamp(24, 11, 30)),
                            ("窗口起点", MONDAY), ("本周右边界", WEEK_END)]:
            self.assertEqual(parse_point(text), value)
        with self.assertRaises(ValueError):
            window("12月28日零点的记录")
        for s in ("零点", "12月25日", "周一25点", "2026年12月20日下午一点"):
            with self.assertRaises(ValueError):
                parse_point(s)

    def test_unsupported_ranges_require_clarification(self):
        for s in ("21日和26日", "20日至25日", "昨天", "上周三", "夜班", "25日早班",
                  "本周最后0分钟", "12月23日22点至2点", "12月26日10:75到11:00",
                  "12月27日23:50到次日00:10", "本周前8天", "26日-22日",
                  "12月32日", "2025年12月22日", "12月25日00:00:10到08:00",
                  "12月26日08:00至08:00", "12月23日13点到14点、14点到15点"):
            with self.subTest(question=s), self.assertRaises(ValueError):
                window(s)


if __name__ == "__main__":
    unittest.main()
