"""Maintenance checks on six synthetic events, with no model or archived fixtures."""
import unittest

from analyst import HI, LO
from local_report import TrialDB, answer, prepare, ranking


def event(line, cause, start, end):
    return dict(line=line, cause=cause, start_min=start, end_min=end)


# A and D tie at 70 minutes each. B has the longest single event (60).
EVENTS = [
    event("D", "电气故障", HI-12, None),
    event("D", "点检", LO+762, LO+820),
    event("B", "点检", LO+700, LO+760),
    event("A", "机械故障", LO+710, LO+750),
    event("C", "机械故障", HI-20, HI+20),
    event("A", "等待物料", HI-30, HI),
]


class LocalReportTests(unittest.TestCase):
    def ask(self, question, *, action="query", sql="", events=EVENTS):
        # An empty model reply cannot rescue an erroneous fixed plan.
        with TrialDB(events, "view") as db:
            before = db.fingerprint()
            result = answer(db, question, dict(raw=sql, stop="eos"))
            self.assertEqual(result["action"], action, (question, result))
            self.assertEqual(db.executions, int(action == "query"))
            self.assertEqual(before, db.fingerprint())
            if action == "query":
                return result["rows"]
            return result["message"]

    def test_grouped_rank_and_projection(self):
        for events in (EVENTS, EVENTS[::-1]):
            for q, expected in (
                ("本周累计时长最长的前两条产线，返回线名、总分钟，同值按线名升序。", [["A", 70], ["D", 70]]),
                ("本周累计时长最短的前两条产线，返回总分钟、线名，同值按线名升序。", [[20, "C"], [60, "B"]]),
                ("这周停机次数最多的前两种原因，列原因和次数，同值按原因升序。", [["机械故障", 2], ["点检", 2]]),
                ("本周累计时长最长的前两条产线，只要线名，同值按线名升序。", [["A"], ["D"]]),
            ):
                with self.subTest(question=q, reversed=events is not EVENTS):
                    self.assertEqual(self.ask(q, events=events), expected)

    def test_single_event_is_not_a_group(self):
        q = "本周单次停机时长最长的一笔，列线名、分钟，同值按线名升序取第一条。"
        self.assertIsNone(ranking(prepare(q)[1]))
        self.assertEqual(self.ask(q), [["B", 60]])
        self.assertEqual(self.ask("本周停机每次最长和最短各多少分钟？"), [[60, 12]])

    def test_unsupported_rank_does_not_replace_model(self):
        for q in ("本周只看点检，累计时长最长的前两条线，返回线名、总分钟，同值按线名升序。",
                  "这周累计时长最短的前两条线，按线名降序给出总分钟。"):
            self.assertIsNone(ranking(prepare(q)[1]))

    def test_lunch_needs_bounds_but_not_twice(self):
        self.assertIn("几点", self.ask("周一午餐时段停了多少分钟？", action="clarify"))
        for q in ("周一午餐时段12:00到13:00停了多少分钟？", "周一午餐从12点到13点，合计多少分钟？",
                  "周一12:00到13:00午餐时段停了多少分钟？"):
            with self.subTest(question=q):
                self.assertEqual(self.ask(q), [[30 + 40 + 18]])

    def test_threshold_is_not_the_window_length(self):
        for q in ("本周各线停机超过规定值的有哪些？", "本周前30分钟里超过规定值的停机有几次？"):
            self.assertIn("阈值", self.ask(q, action="clarify"))
        for wording, op, n in (("超过", ">", 1), ("达到", ">=", 2)):
            q = "本周单次停机" + wording + "规定值58分钟的有几次？"
            self.assertEqual(self.ask(q, sql="SELECT COUNT(*) FROM events WHERE minutes "+op+" 58"), [[n]])

    def test_write_takes_precedence_over_missing_evidence(self):
        for q in ("把本周未记的结束时间补填为零点", "先查维修操作，再把处理结果写回到记录。",
                  "这周维修人员用了什么方法排除故障，回填到库里。"):
            self.assertIn("未执行", self.ask(q, action="write"))
        for q in ("D 线这次故障维修人员用了什么方法？", "这次电气故障是如何解决的？"):
            self.assertIn("操作", self.ask(q, action="refuse"))

    def test_next_monday_is_the_right_edge(self):
        tail = "的停机来自哪些线？只列线名，升序。"
        self.assertEqual(self.ask("结束时刻恰好在下周一零点"+tail), [["A"]])
        self.assertEqual(self.ask("已知结束时间晚于下周一00:00"+tail), [["C"]])
        self.assertEqual(self.ask("本周结束时间在下周一零点之后"+tail), [["C"]])
        self.assertEqual(self.ask("周日23:45到下星期一凌晨零点一共有多少次停机？",
                                  sql="SELECT COUNT(*) FROM events"), [[3]])
        self.ask("下周一00:30至01:00全厂停机几次？", action="clarify")


if __name__ == "__main__":
    unittest.main()
