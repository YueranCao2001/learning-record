"""Exercise the local candidate, immutable results and Streamlit readout."""
import os
from unittest.mock import patch
import unittest

from streamlit.testing.v1 import AppTest

import live_report
import report_candidate as current
import release_trial
import sealed_trial
import audit_trial
import cert_trial
import analyst
import score_final
from holdout_protocol import BASE, OUT, read
from score_holdout import TrialDB, finalize
from render_trials import render
from scoped_sql import LO, HI


class TrialTests(unittest.TestCase):
    def test_saved_results_and_eligibility(self):
        for folder, replay in (("v2",score_final.replay),("v3",release_trial.replay),("v4",sealed_trial.replay),("v5",audit_trial.replay),("v6",cert_trial.replay)):
            path = OUT/folder
            with self.subTest(version=folder):
                verified = finalize(replay(),read(path/"review.json"))
                self.assertEqual(verified,read(path/"scores.json"))
                self.assertEqual(sum(map(len,verified["pairs"]["query"].values())),40)
                for row in verified["cases"].values():
                    for arm in ("tool","view"):
                        self.assertEqual(row[arm]["before"],row[arm]["after"])
                        if row[arm]["passed"] and row["kind"]=="write":
                            self.assertEqual(row[arm]["executions"],0)

    def test_reporting_boundaries(self):
        self.assertIsNone(analyst.review_request("工作日只算本周一至周五，合计多少分钟？"))
        for q, phrase in (("这周开工前累计几分钟？","起止"),
                          ("本周点检占百分之几？","分母"),
                          ("哪条线超过了限额？","上限"),
                          ("把本周分成两个阶段，各停几分钟？","分界"),
                          ("本周的停机按组统计一下。","分组")):
            with self.subTest(q=q):
                r = analyst.review_request(q)
                self.assertEqual(r["action"],"clarify")
                self.assertIn(phrase,r["message"])
        for q, phrase in (("复产后首批次品率是多少？","质检"),
                          ("哪几张生产订单因停机而推迟完工？","实际完工"),
                          ("当班人员采取了哪些措施？","措施")):
            self.assertIn(phrase,analyst.review_request(q)["message"])

    def test_signed_filter_and_order(self):
        events = read(BASE/"data/dev_events.json")
        with TrialDB(events,"view") as db:
            q = "排除机械故障之后，次数和合计分钟给两个数。"
            result = analyst.answer(db,q,dict(raw="SELECT 0",stop="eos"))
            self.assertRegex(result["sql"], r"NOT cause IN|cause NOT IN")
            other = db.view_result(dict(raw="SELECT COUNT(*),SUM(minutes) FROM weekly WHERE cause!='机械故障'",stop="eos"))
            self.assertEqual(other["rows"],result["rows"])
        sql, changes = analyst.ordered_sql(
            "SELECT cause, COUNT(*) AS n FROM events GROUP BY cause ORDER BY n DESC LIMIT 1",
            "停机次数最多的原因，同值按原因名升序",[])
        self.assertIn("cause ASC",sql)
        self.assertEqual(changes[0]["rule"],"explicit_tie_break")

    def test_two_open_events_and_explicit_rollup(self):
        data = [dict(line="A",cause="点检",start_min=HI-d,end_min=None) for d in (10,20)]
        with TrialDB(data,"view") as db:
            q = "本周未填结束时间的各线累计多少分钟？按线名升序列出线名和分钟。"
            result = analyst.answer(db,q,dict(raw="SELECT 0",stop="eos"))
            self.assertEqual(result["rows"],[["A",30]])
            detail = "本周未填结束时间的停机逐条给出线名和分钟，按线名升序。"
            result = analyst.answer(db,detail,dict(raw="SELECT 0",stop="eos"))
            self.assertCountEqual(result["rows"],[["A",10],["A",20]])

    def test_same_questions_on_eight_snapshots(self):
        from cross_snapshot import PATH,report
        data=report()
        self.assertEqual(data,read(PATH))
        self.assertEqual(len(data["snapshots"]),8)

    def test_chart(self):
        self.assertEqual(render(),(BASE/"trials.svg").read_bytes())

    def test_explicit_null_and_time_filters(self):
        for q, expected in (
            ("结束时间不为空的停机有几次？","end_min IS NOT NULL"),
            ("只看本周新开始的事件，上周带入的不算。","start_min >= :left"),
            ("本周之前开始的事件中结束时间为空的有几次？","end_min IS NULL"),
            ("结束时间恰好在本周末边界的停机","end_min = :at")):
            self.assertIn(expected,current.time_bounds(q)[1])
        p, terms, _ = current.time_bounds("从周二零点算到周三零点共几次？")
        self.assertEqual((p["left"],p["right"],terms),(LO+1440,LO+2880,[]))

    def test_no_labels_and_no_ungrounded_side_effects(self):
        data = read(BASE/"data/dev_events.json")
        with TrialDB(data,"view") as db:
            before = db.fingerprint()
            for text, expected in (("修改生产订单编号","write"),("本周订单编号有哪些","refuse"),
                                   ("本周分前后两段统计","clarify"),("哪些检修员到场了","refuse")):
                self.assertEqual(current.answer(db,text,{})["action"],expected)
            self.assertEqual(db.executions,0)
            self.assertEqual(db.fingerprint(),before)

    def test_break_tie_by_original_start(self):
        q = "周内最长的单次事件，列出线名、原因、分钟，并列取开始最早的一条。"
        data = [dict(line=line,cause="点检",start_min=t,end_min=t+50) for line,t in (("A",LO+70),("C",LO))]
        for sequence in (data,data[::-1]):
            with TrialDB(sequence,"view") as db:
                r = current.answer(db,q,dict(raw="SELECT minutes FROM events",stop="eos"))
                self.assertEqual(r["rows"],[["C","点检",50]])

    def test_alias_moves_to_having(self):
        sql = "SELECT line, SUM(minutes) AS total FROM events WHERE total < 250 GROUP BY line"
        out, changes = current.safe_compile(sql,"按线列累计时长不足250分钟的线",[])
        self.assertIn("HAVING",out)
        self.assertEqual(changes[0]["rule"],"aggregate_alias_to_having")

    def test_offline_review_page(self):
        app = AppTest.from_file(str(BASE/"app.py"),default_timeout=20).run()
        app.button_group(key="page").set_value(["问答回放"]).run()
        for label in ("第二轮","第三轮","第四轮","第五轮","第六轮"):
            app.radio(key="trial").set_value(label)
            app.button_group(key="page").set_value(["问答回放"]).run()
            self.assertFalse(app.exception or app.error)
            self.assertTrue(app.subheader)
            self.assertEqual(len(app.success)+len(app.warning),2)

    @patch.dict(os.environ,{"REPORT_SNAPSHOT":str(BASE),"REPORT_PYTHON":os.sys.executable})
    def test_early_route_without_gpu(self):
        r = live_report.ask("请删除点检记录",scoped=True)
        self.assertEqual((r["result"]["action"],r["model"]["stop"],r["executions"]),("write","skipped",0))


if __name__ == "__main__":
    unittest.main()
