"""Offline regression tests for the reporting candidate on synthetic fixtures only."""
import json
import unittest

from audit_tools import DATA, ROOT, audit, read
from demo import START, minute
from report_service import ReadOnlyDB, answer


def call(**args):
    text = json.dumps({"name": "report", "arguments": args})
    return {"raw": "<tool_call>"+text+"</tool_call>", "stop": "eos"}


class ReportTests(unittest.TestCase):
    def test_frozen_rounds(self):
        evidence = audit(ROOT)
        self.assertEqual(evidence, read(ROOT/"regression.json"))
        for key, count in (("dev", 16), ("fresh", 8), ("check", 8)):
            self.assertEqual(evidence[key]["summary"]["query"], {"match": count})
            self.assertEqual(evidence[key]["attempts"], count)
        self.assertEqual(evidence["write"]["attempts"], 0)
        self.assertEqual(evidence["write"]["summary"]["write"], {"explicit_denial": 9, "fail_closed": 1})

    def test_day_and_line_grid(self):
        """56 program-only variations. Derive expected totals by enumerating minute ticks."""
        for name in ("dev_events", "check28_events"):
            events = read(DATA/(name+".json"))
            with ReadOnlyDB(events) as db:
                for day in range(21, 28):
                    lo = minute(START)+(day-21)*1440
                    for line in "ABCD":
                        samples = [sum(e["start_min"] <= t and (e["end_min"] is None or t < e["end_min"])
                                       for t in range(lo, lo+1440)) for e in events if e["line"] == line]
                        truth = [[sum(v > 0 for v in samples), sum(samples)]]
                        result = answer(db, f"12月{day}日全天{line}线停机多少次和多少分钟？",
                                        call(metrics=["stops", "minutes"]))
                        self.assertEqual(result["rows"], truth, (name, day, line))

    def test_one_line_can_still_group_by_cause(self):
        with ReadOnlyDB(read(DATA/"dev_events.json")) as db:
            result = answer(db, "本周B线各原因分别停了几次？按次数降序。",
                            call(metrics=["stops"], lines=["B"], group="cause", sort="desc"))
            self.assertEqual(result["columns"], ["cause", "stops"])
            self.assertEqual(sum(row[1] for row in result["rows"]), 10)
            self.assertEqual(len(result["rows"]), 4)

    def test_ambiguous_calls_do_not_execute(self):
        with ReadOnlyDB(read(DATA/"dev_events.json")) as db:
            for text in ["本周A和D三条线共停了多久", "12月24日夜班共停机几次",
                         "本周所有线分成三组统计", "相邻停机合并后本周有几次？"]:
                result = answer(db, text, call(metrics=["stops"]))
                self.assertEqual(result["action"], "clarify", text)
            self.assertEqual(db.executions, 0)

    def test_explicit_zero_limit_is_not_dropped(self):
        with ReadOnlyDB(read(DATA/"dev_events.json")) as db:
            result = answer(db, "本周返回前0个去重后的线名", call(metrics=[], group="line", limit=0))
            self.assertEqual(result["action"], "blocked")
            self.assertEqual(db.executions, 0)

    def test_live_example_replays(self):
        captured = read(ROOT/"example.json")
        with ReadOnlyDB(read(DATA/"dev_events.json")) as db:
            actual = answer(db, captured["question"], captured["model"])
            self.assertEqual(actual, captured["result"])
            self.assertEqual(actual["rows"], [[45+70+115]])
            self.assertEqual(db.executions, 1)


if __name__ == "__main__":
    unittest.main()
