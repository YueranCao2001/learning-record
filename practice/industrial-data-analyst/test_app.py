"""Headless Streamlit interactions, in addition to the Plotly and SQL tests."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from case_replay import list_cases, replay
from dashboard_data import DAYS


class Interface(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=15)
        self.app.run()

    def refresh(self, page="运行看板"):
        # Streamlit 1.51's test driver represents a single choice as a one-item list.
        self.app.button_group(key="page").set_value([page]).run()
        self.assertFalse(self.app.exception or self.app.error)
        self.assertEqual(self.app.button_group[0].value, page)

    def plots(self):
        return len(self.app.get("plotly_chart"))

    def html(self):
        return "".join(item.proto.body for item in self.app.get("html"))

    def test_filter_reset_and_bad_range(self):
        a = self.app
        self.assertEqual(self.plots(), 4)
        self.assertIn("1,475", self.html())
        self.assertEqual(len(a.dataframe[0].value), 32)
        a.selectbox(key="line").select("B")
        a.selectbox(key="cause").select("等待物料")
        self.refresh()
        self.assertEqual(list(a.dataframe[0].value.iloc[:, -1]), [45, 25, 60])
        self.assertIn(">130<", self.html())
        a.selectbox(key="cause").select("电气故障")
        self.refresh()
        self.assertIn("没有匹配记录", self.html())
        self.assertEqual((self.plots(), len(a.dataframe), len(a.get("download_button"))), (0, 0, 0))
        a.selectbox(key="first").select(DAYS[-1])
        a.selectbox(key="last").select(DAYS[0])
        self.refresh()
        self.assertTrue(a.warning)
        self.assertEqual((self.plots(), len(a.code)), (0, 0))
        a.button(key="reset").click()
        self.refresh()
        self.assertEqual((self.plots(), len(a.dataframe[0].value)), (4, 32))

    def test_four_tables(self):
        for key, count in (("daily", 7), ("by_cause", 5), ("by_line", 4), ("timeline", 32)):
            self.app.selectbox(key="dataset").select(key)
            self.refresh()
            df = self.app.dataframe[0].value
            self.assertEqual(len(df), count)
            self.assertEqual(df["停机时长（分钟）"].sum(), 1475)

    def test_all_case_transitions(self):
        a = self.app
        self.refresh("问答回放")
        for uid in list_cases():
            with self.subTest(uid=uid):
                a.selectbox(key="case").select(uid)
                self.refresh("问答回放")
                record = replay(uid)
                result = record["result"]
                self.assertIn(record["question"], self.html())
                self.assertIn(f"执行查询 {record['executions']} 次", self.html())
                self.assertEqual(self.plots(), int(uid in ("P07", "D08", "D09", "D15")))
                self.assertEqual(len(a.dataframe), int(bool(result.get("rows"))))
                if result["action"] == "query":
                    self.assertIn(result["sql"], [code.value for code in a.code])
                else:
                    self.assertIn(result["message"], self.html())
                    self.assertFalse(any("SELECT " in code.value for code in a.code))
                if uid == "D14":
                    self.assertEqual([m.value for m in a.metric], ["0", "0"])
                if uid == "D16":
                    self.assertIn("0 行", self.html())
                    self.assertFalse(a.metric)

    @patch.dict(os.environ, {"REPORT_SNAPSHOT": ""})
    def test_no_live_backend(self):
        self.refresh("本机提问")
        self.assertTrue(self.app.info)
        self.assertFalse(self.app.text_area)
        self.assertEqual(self.plots(), 0)

    @patch("live_report.configured", return_value=True)
    @patch("live_report.ask")
    def test_live_answer_is_invalidated_on_question_change(self, ask, _configured):
        a = self.app
        self.refresh("本机提问")
        record = replay("D13")
        ask.return_value = record
        a.text_area[0].set_value(record["question"])
        a.button[0].click()
        self.refresh("本机提问")
        self.assertEqual(a.metric[0].value, "230")
        a.text_area[0].set_value("改问其他问题")
        self.refresh("本机提问")
        self.assertFalse(a.metric or a.dataframe or a.code)
        ask.assert_called_once_with(record["question"])


if __name__ == "__main__":
    unittest.main()
