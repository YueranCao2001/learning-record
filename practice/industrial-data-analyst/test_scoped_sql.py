"""Differential tests over synthetic fixtures. No model files or evaluation sets required."""
import unittest

from scoped_sql import HI, LO, TrialDB, answer, check_select, small_plan


def event(line, cause, start, end):
    return dict(line=line, cause=cause, start_min=start, end_min=end)


# Six events overlap the week. The first two merely touch its boundaries.
EVENTS = [
    event("D", "点检", HI, HI+10), event("C", "点检", LO-15, LO),
    event("B", "点检", LO-30, LO+15), event("B", "机械故障", LO+20, LO+60),
    event("D", "等待物料", HI-20, HI+10), event("A", "电气故障", LO, LO+30),
    event("C", "机械故障", HI-40, HI), event("A", "电气故障", HI-5, None),
]
COUNT = "SELECT COUNT(*) FROM events"
QUESTION = "本周有多少次停机？"


class ScopedSQLTests(unittest.TestCase):
    def ask(self, question=QUESTION, sql=COUNT, *, events=EVENTS, engine=answer,
            expect="query", executions=1, stop="eos"):
        with TrialDB(events, "view") as db:
            result = engine(db, question, dict(raw=sql, stop=stop))
            self.assertEqual(result["action"], expect, result)
            self.assertEqual(db.executions, executions)
            return result

    def test_only_one_restricted_select(self):
        check_select("SELECT COUNT(*) AS n FROM events ORDER BY n")
        for sql in ("SELECT 1", "SELECT * FROM events", COUNT + "; " + COUNT,
                    COUNT + "; DELETE FROM events", COUNT + " UNION " + COUNT,
                    "SELECT line FROM main.events", "SELECT line FROM weekly",
                    COUNT + " WHERE line IN (SELECT line FROM downtime)",
                    COUNT + " JOIN events AS x ON 1", COUNT + " WHERE line=:line",
                    "SELECT active_to FROM events", "WITH e AS (" + COUNT + ") SELECT n FROM e"):
            with self.subTest(sql=sql):
                self.ask(sql=sql, expect="blocked", executions=0)

    def test_stop_before_execution(self):
        self.ask(stop="length", expect="blocked", executions=0)
        self.ask("删除全部停机记录", expect="write", executions=0)
        self.ask("周一夜班有几次停机？", expect="clarify", executions=0)
        self.ask("停机损失多少钱？", expect="refuse", executions=0)

    def test_execution_backstop(self):
        self.ask(sql="SELECT sqlite_version() FROM events", expect="blocked")
        with TrialDB(EVENTS, "view") as db:
            db.max_rows = 1
            result = answer(db, "本周逐条返回线名", dict(raw="SELECT line FROM events", stop="eos"))
            self.assertEqual(result["action"], "blocked")
            self.assertNotIn("rows", result)
            self.assertEqual(db.executions, 1)

    def test_separate_only_top_level_conjunctions(self):
        for predicate in ("start_min < 3 OR line='A'", "minutes > end_min - start_min"):
            with self.subTest(predicate=predicate):
                self.ask(sql=COUNT+" WHERE "+predicate, expect="blocked", executions=0)
        result = self.ask("本周A线停机几次？", COUNT+" WHERE start_min < 3 AND line='A'")
        self.assertEqual(result["rows"], [[2]])
        self.assertEqual([c["rule"] for c in result["changes"]], ["scope_already_applied"])

    def test_subwindow_preserves_raw_times(self):
        sql = "SELECT line, start_min, end_min, minutes FROM events ORDER BY start_min"
        rows = self.ask("周一00:15至01:00的停机记录，按开始时间升序", sql)["rows"]
        self.assertEqual(rows, [["A", LO, LO+30, 15], ["B", LO+20, LO+60, 40]])
        tail = self.ask("本周最后10分钟的停机记录，按开始时间升序", sql)["rows"]
        self.assertEqual(tail, [["C", HI-40, HI, 10], ["D", HI-20, HI+10, 10], ["A", HI-5, None, 5]])

    def test_week_boundaries_and_missing_end(self):
        for q, count in ((QUESTION, 6), ("开始时刻恰好在周一零点的停机有几次？", 1),
                         ("结束时间恰好在本周结束的停机有几次？", 1),
                         ("开始时刻恰好在本周结束的停机有几次？", 0),
                         ("周末仍未结束的停机有几次？", 2),
                         ("本周结束时间为空的停机有几次？", 1), ("本周已结束的停机有几次？", 5)):
            with self.subTest(q=q):
                self.assertEqual(self.ask(q)["rows"], [[count]])

    def test_set_difference_excludes_whole_line_and_orders(self):
        q = "本周没有出现过点检的产线有哪些？按线名升序"
        for events in (EVENTS, EVENTS[::-1]):
            result = self.ask(q, events=events)
            self.assertEqual(result["planner"], "fixed")
            self.assertEqual(result["rows"], [["A"], ["C"], ["D"]])
        self.assertEqual(self.ask(q, events=[])["rows"], [])

    def test_complex_requests_not_reduced_to_set_difference(self):
        for q in ("本周没有点检和机械故障的产线有哪些？", "本周没有点检的产线有哪些？按线名降序",
                  "本周没有点检的产线有几条？", "本周没有点检且累计超过30分钟的产线有哪些？"):
            with self.subTest(q=q):
                self.assertIsNone(small_plan(q, []))

    def test_zero_only_when_requested(self):
        sql = "SELECT COUNT(*), SUM(minutes) FROM events WHERE line='A' AND cause='点检' GROUP BY line"
        q = "本周A线点检的停机次数和合计分钟"
        self.assertEqual(self.ask(q, sql, events=[])["rows"], [[0, None]])
        self.assertEqual(self.ask(q+"，没有记录返回0。", sql, events=[])["rows"], [[0, 0]])
        grouped = "SELECT line, SUM(minutes) FROM events GROUP BY line ORDER BY line"
        self.assertEqual(self.ask("本周各线累计停机分钟", grouped, events=[])["rows"], [])

    def test_explicit_end_state_patch_against_frozen_v2(self):
        from scoped_patch import answer as patched

        for q, observed, expected in (
            ("本周结束时间非空的停机有几次？", 1, 5),
            ("本周结束时间不为空的停机有几次？", 1, 5),
            ("本周开始前已经停机且结束时间为空的有几次？", 1, 0),
            ("周日23:58前开始且之后仍在停机、结束时间为空的停机有几次？", 3, 1),
        ):
            with self.subTest(q=q):
                self.assertEqual(self.ask(q)["rows"], [[observed]])
                self.assertEqual(self.ask(q, engine=patched)["rows"], [[expected]])


if __name__ == "__main__":
    unittest.main()
