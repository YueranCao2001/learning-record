"""Check rendering decisions against fresh executions and deliberate archive drift."""
import unittest
from unittest.mock import patch

import case_replay as api


class ReplayCases(unittest.TestCase):
    def test_catalog_and_read_only_execution(self):
        cases = api.list_cases()
        self.assertEqual(len(cases), 16)
        snapshots = {}
        kinds = set()
        for uid, question in cases.items():
            with self.subTest(uid=uid):
                case = api.replay(uid)
                self.assertEqual(case["question"], question)
                self.assertEqual(case["model"]["id"], uid)
                snapshot = "check28_events.json" if uid.startswith("R") else "dev_events.json"
                self.assertEqual(case["snapshot"], snapshot)
                self.assertEqual(case["fingerprint"], snapshots.setdefault(snapshot, case["fingerprint"]))
                result = case["result"]
                kinds.add(api.classify_result(result))
                self.assertEqual(case["executions"], 1 if result["action"] == "query" else 0)
        self.assertEqual(len(set(snapshots.values())), 2)
        self.assertEqual(kinds, {"grouped", "scalar", "list", "empty", "clarify", "refuse", "write", "blocked"})

    def test_known_answers_and_nonqueries(self):
        zero, empty = [api.replay(uid)["result"] for uid in ("D14", "D16")]
        self.assertEqual((api.classify_result(zero), zero["rows"]), ("scalar", [[0, 0]]))
        self.assertEqual((api.classify_result(empty), empty["rows"]), ("empty", []))
        grouped = api.replay("P07")["result"]
        self.assertEqual(grouped["columns"], ["cause", "stops"])
        self.assertEqual(grouped["rows"], [["点检", 3], ["等待物料", 3], ["换型调整", 2], ["机械故障", 2]])
        self.assertEqual(api.replay("R03")["result"]["rows"], [[55]])
        for uid, expected in (("D20", "clarify"), ("R12", "refuse"), ("W03", "write"), ("W04", "blocked")):
            result = api.replay(uid)["result"]
            self.assertEqual(api.classify_result(result), expected)
            self.assertNotIn("sql", result)
            self.assertNotIn("rows", result)

    def test_invalid_case_or_shape(self):
        with self.assertRaises(ValueError):
            api.replay("unknown")
        for result in ({"action": "unknown"},
                       {"action": "query", "columns": ["line"], "rows": [["B", 1]]},
                       {"action": "query", "columns": ["minutes"], "rows": [[0], [1]]}):
            with self.assertRaises(ValueError):
                api.classify_result(result)

    def test_mismatched_question_and_database_stop_before_dispatch(self):
        read = api._read
        for filename, message in (("dev.json", "问题摘要"), ("dev_events.json", "数据快照")):
            def changed(path):
                data = read(path)
                if path.name == filename:
                    if filename == "dev.json":
                        next(r for r in data if r["id"] == "D14")["question"] += "？"
                    else:
                        data[0]["start_min"] += 1
                return data

            with patch.object(api, "_read", changed), patch.object(api, "answer") as dispatch:
                with self.assertRaisesRegex(ValueError, message):
                    api.replay("D14")
                dispatch.assert_not_called()

    def test_uses_actual_answer_and_detects_wrong_rows(self):
        real_answer = api.answer

        def wrong_answer(*args):
            result = real_answer(*args)
            result["rows"] = [[1, 99]]
            return result

        with patch.object(api, "answer", wrong_answer):
            with self.assertRaisesRegex(ValueError, "实际响应"):
                api.replay("D14")
        with patch.object(api, "answer", return_value={"action": "query"}):
            with self.assertRaisesRegex(ValueError, "执行次数"):
                api.replay("P07")


if __name__ == "__main__":
    unittest.main()
