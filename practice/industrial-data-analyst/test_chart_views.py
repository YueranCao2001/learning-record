"""Check what Plotly and CSV actually receive from the development snapshot."""
import codecs
import csv
import io
import json
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from chart_views import (COLORS, TEAL, answer_chart, causes_chart, csv_bytes,
                         daily_chart, lines_chart, table, timeline_chart)
from dashboard_data import CAUSES, DAYS, LINES, build_dashboard


EVENTS = json.loads((Path(__file__).parent / "data/dev_events.json").read_text(encoding="utf8"))


def view(first=0, last=6, lines=LINES, causes=CAUSES):
    return build_dashboard(EVENTS, DAYS[first], DAYS[last], lines, causes)


class DashboardChartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.week = view()
        cls.filtered = view(4, 5, ["A"], ["等待物料"])

    def test_line_bar_lengths_and_printed_values_are_minutes(self):
        for data in (self.week, self.filtered):
            rows = data["by_line"]
            bar, = lines_chart(data).data
            self.assertEqual((bar.type, bar.orientation), ("bar", "h"))
            self.assertEqual(list(bar.y), [r["line"] + " 线" for r in rows])
            self.assertEqual(list(bar.x), [r["minutes"] for r in rows])
            self.assertEqual(list(map(int, bar.text)), list(bar.x))
            self.assertEqual(sum(bar.x), data["minutes"])
            self.assertIn("%{x} 分钟", bar.hovertemplate)
            for value, color in zip(bar.x, bar.marker.color, strict=True):
                self.assertEqual(color == TEAL, value == max(bar.x))

    def test_daily_values_and_intersections_including_zero_days(self):
        for data in (self.week, self.filtered, view(5, 5), view(lines=[])):
            rows = data["daily"]
            fig = daily_chart(data)
            trace, = fig.data
            self.assertEqual(trace.type, "scatter")
            self.assertEqual(list(trace.x), [r["date"][5:].replace("-", "/") for r in rows])
            self.assertEqual(list(trace.y), [r["minutes"] for r in rows])
            self.assertEqual(list(map(int, trace.text)), list(trace.y))
            self.assertEqual([v[0] for v in trace.customdata], [r["stops"] for r in rows])
            self.assertIn("%{y} 分钟", trace.hovertemplate)
            self.assertIn("%{customdata[0]} 次", trace.hovertemplate)
            self.assertGreater(fig.layout.yaxis.range[1], max(trace.y))
        self.assertEqual(list(daily_chart(self.filtered).data[0].y), [30, 40])
        self.assertEqual(self.filtered["stops"], 1)

    def test_cause_slices_and_center_total_follow_filters(self):
        for data in (self.week, self.filtered):
            rows = data["by_cause"]
            fig = causes_chart(data)
            pie, = fig.data
            self.assertEqual(pie.type, "pie")
            self.assertFalse(pie.sort)
            self.assertEqual(list(pie.labels), [r["cause"] for r in rows])
            self.assertEqual(list(pie.values), [r["minutes"] for r in rows])
            self.assertEqual(list(pie.marker.colors), [COLORS[name] for name in pie.labels])
            self.assertIn("%{value} 分钟", pie.hovertemplate)
            self.assertIn("%{percent}", pie.hovertemplate)
            center, = fig.layout.annotations
            self.assertIn(f"{sum(pie.values):,}", center.text)
            self.assertIn("产线分钟", center.text)

    def test_timeline_bar_bases_and_millisecond_lengths_recover_every_row(self):
        for data in (self.week, self.filtered, view(6, 6, ["C"], ["机械故障"])):
            fig = timeline_chart(data)
            self.assertEqual(fig.layout.xaxis.type, "date")
            self.assertEqual(tuple(fig.layout.xaxis.range), (
                datetime.fromisoformat(data["daily"][0]["date"]),
                datetime.fromisoformat(data["daily"][-1]["date"]) + timedelta(days=1)))
            observed = []
            for trace in fig.data:
                self.assertEqual((trace.type, trace.orientation), ("bar", "h"))
                self.assertEqual(trace.marker.color, COLORS[trace.name])
                self.assertIn("%{customdata[2]} 分钟", trace.hovertemplate)
                for line, start, ms, hover in zip(trace.y, trace.base, trace.x, trace.customdata, strict=True):
                    end = datetime.fromisoformat(start) + timedelta(milliseconds=ms)
                    end_text = end.strftime("%Y-%m-%d %H:%M")
                    self.assertEqual(ms, hover[2] * 60_000)
                    self.assertEqual(list(hover[:2]), [start[5:], end_text[5:]])
                    observed.append((line, trace.name, start, end_text, hover[2]))
            self.assertCountEqual(observed, [(r["line"] + " 线", r["cause"], r["start"], r["end"],
                                              r["minutes"]) for r in data["timeline"]])

    def test_clipped_cross_midnight_and_open_events(self):
        for day, line, cause, start, end, minutes in (
                (5, "A", "等待物料", "12-26 00:00", "12-26 00:40", 40),
                (6, "C", "机械故障", "12-27 22:50", "12-28 00:00", 70)):
            event, = timeline_chart(view(day, day, [line], [cause])).data
            self.assertEqual(list(event.base), ["2026-" + start])
            self.assertEqual(list(event.x), [minutes * 60_000])
            self.assertEqual(list(event.customdata[0]), [start, end, minutes])

    def test_csv_headers_and_all_rows_round_trip_without_index(self):
        for name, headers in (
                ("by_line", ["产线", "停机时长（分钟）", "停机次数"]),
                ("by_cause", ["原因", "停机时长（分钟）", "停机次数"]),
                ("daily", ["日期", "停机时长（分钟）", "停机次数"]),
                ("timeline", ["产线", "原因", "开始（UTC+8）", "结束（UTC+8）", "停机时长（分钟）"])):
            for data in (self.week, self.filtered):
                rows = data[name]
                blob = csv_bytes(table(rows))
                self.assertTrue(blob.startswith(codecs.BOM_UTF8))
                decoded = list(csv.reader(io.StringIO(blob.decode("utf-8-sig"))))
                self.assertEqual(decoded[0], headers)
                self.assertEqual(decoded[1:], [list(map(str, row.values())) for row in rows])

    def test_named_columns_preserve_order_for_empty_export(self):
        frame = table([], columns=["cause", "stops", "longest", "lines"])
        self.assertEqual(csv_bytes(frame).decode("utf-8-sig"), "原因,停机次数,最长一次（分钟）,产线数\n")


class AnswerChartTests(unittest.TestCase):
    def test_selected_measure_and_units_in_multi_measure_answer(self):
        result = dict(columns=["line", "minutes", "stops", "longest", "causes"],
                      rows=[("C", 395, 7, 115, 4), ("A", 425, 8, 125, 5)])
        for key, unit, expected in (("minutes", "分钟", [395, 425]), ("stops", "次", [7, 8]),
                                    ("longest", "分钟", [115, 125]), ("causes", "个", [4, 5])):
            with self.subTest(key=key):
                bar, = answer_chart(result, key).data
                self.assertEqual(list(bar.y), ["C 线", "A 线"])
                self.assertEqual(list(bar.x), expected)
                self.assertIn("%{x} " + unit, bar.hovertemplate)

    def test_cause_labels_and_colors_match_pie(self):
        result = dict(columns=["cause", "lines"], rows=[["机械故障", 4], ["电气故障", 2]])
        bar, = answer_chart(result, "lines").data
        self.assertEqual(list(bar.y), ["机械故障", "电气故障"])
        self.assertEqual(list(bar.marker.color), [COLORS["机械故障"], COLORS["电气故障"]])
        self.assertEqual(list(bar.x), [4, 2])
        self.assertIn("%{x} 个", bar.hovertemplate)

    def test_no_plot_for_scalar_list_empty_result_or_missing_measure(self):
        for cols, rows, key in (
                (["minutes"], [[1475]], "minutes"), (["line"], [["A"]], "line"),
                (["line", "stops"], [], "stops"), (["date", "stops"], [[DAYS[0], 6]], "stops"),
                (["line", "stops"], [["A", 8]], "minutes"), (["line", "stops"], [["A", 8]], "line")):
            with self.subTest(columns=cols, key=key), self.assertRaises(ValueError):
                answer_chart(dict(columns=cols, rows=rows), key)

    def test_non_query_actions_do_not_render_even_with_rows(self):
        for action in ("refuse", "clarify", "write"):
            with self.subTest(action=action), self.assertRaises(ValueError):
                answer_chart(dict(action=action, columns=["line", "minutes"], rows=[["A", 425]]), "minutes")
        with self.assertRaises(ValueError):
            answer_chart(dict(action="refuse"), "minutes")

    def test_reject_bad_indicator_bad_width_and_non_numeric_measure(self):
        for key, row in (("unknown", ["A", 5]), ("cause", ["A", "点检"]), ("minutes", ["A"]),
                         ("minutes", ["A", 12, 4]), ("minutes", [1, 12]), ("minutes", ["A", None]),
                         ("minutes", ["A", "12"]), ("minutes", ["A", True]), ("minutes", ["A", -1])):
            with self.subTest(key=key, row=row), self.assertRaises(ValueError):
                answer_chart(dict(columns=["line", key], rows=[row]), key)
        fig = answer_chart(dict(columns=["line", "stops"], rows=[["A", 0]]), "stops")
        self.assertEqual(list(fig.data[0].x), [0])
        self.assertGreater(fig.layout.xaxis.range[1], 0)


if __name__ == "__main__":
    unittest.main()
