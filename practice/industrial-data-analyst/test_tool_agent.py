import json
import unittest
from datetime import timedelta

from grounding import WEEK, parse_window, reconcile
from tool_agent import compile_report, decode


def packet(name, args):
    data = {"name": name, "arguments": args}
    return "<tool_call>" + json.dumps(data) + "</tool_call>"


class ArgumentTests(unittest.TestCase):
    def test_exactly_one_complete_call(self):
        call = packet("report", {"metrics": ["minutes"]})
        self.assertEqual(decode(call, "eos"), ("report", {"metrics": ["minutes"]}))
        for value, stop in [(call, "length"), (call+call, "eos"), ("deny_write", "eos"),
                            (call.replace('"report"', '"report","name":"report"'), "eos"),
                            (packet("report", {"metrics": [], "extra": 0}), "eos")]:
            with self.subTest(raw=value), self.assertRaises(ValueError):
                decode(value, stop)

    def test_reject_type_confusion_and_out_of_scope(self):
        for bad in ({"metrics": []}, {"op": "gt"}, {"threshold": 4}, {"limit": True},
                    {"group": "line", "limit": 1000}, {"window_start": "2026-12-20 00:00"},
                    {"window_end": "2026-12-21 00:00"}, {"lines": ["B", "B"]},
                    {"lines": []}, {"metrics": ["unlisted"]}, {"lines": ["E"]}):
            with self.subTest(args=bad), self.assertRaises(ValueError):
                compile_report({"metrics": ["stops"], **bad})

    def test_values_bound_and_limit_preserved(self):
        sql, params, cols = compile_report(dict(metrics=["minutes"], group="line",
              cause="换型调整", lines=["A", "D"], threshold=45, op="gt", sort="desc", limit=1))
        self.assertEqual(cols, ["line", "minutes"])
        self.assertNotIn("换型调整", sql)
        self.assertEqual(params["cause"], "换型调整")
        self.assertIn("> :threshold", sql)
        self.assertEqual(params["top"], 1)

    def test_calendar(self):
        left, right = WEEK
        self.assertEqual(parse_window("12月26日全天"), (left+timedelta(days=5), left+timedelta(days=6)))
        self.assertEqual(parse_window("本周最后90分钟"), (right-timedelta(minutes=90), right))
        self.assertEqual(parse_window("12月25日21:30至26日01:45"),
                         (left+timedelta(days=4,hours=21,minutes=30),
                          left+timedelta(days=5,hours=1,minutes=45)))
        self.assertEqual(parse_window("12月25日21:30至次日01:45"), parse_window("12月25日21:30至26日01:45"))

    def test_missing_choices_do_not_guess(self):
        for text, slot in [("请按本周停机表现排名", "metric"), ("本周那两条线共停机几次", "lines"),
                           ("本周超长停机有几次", "threshold"), ("12月29日停机多久", "time")]:
            self.assertEqual(reconcile(text, "report", {"metrics": ["stops"]}),
                             ("ask_user", {"slot": slot}))

    def test_projection_and_metric_count_differ(self):
        a = {"metrics": ["lines"]}
        name, count = reconcile("本周只返回产线数量。", "report", a)
        self.assertEqual(count["metrics"], ["lines"])
        name, names = reconcile("本周只列不重复的线名。", "report", a)
        self.assertEqual((names["metrics"], names["group"]), ([], "line"))
        self.assertEqual(a, {"metrics": ["lines"]})

    def test_refusals_are_not_converted_to_queries(self):
        for name, args in [("deny_write", {}), ("missing_data", {"field": "staff"})]:
            self.assertEqual(reconcile("本周统计", name, args), (name, args))


if __name__ == "__main__":
    unittest.main()
