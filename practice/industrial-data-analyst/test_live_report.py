"""Exercise the local report subprocess boundary without loading model weights."""
import json
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

import live_report as live


class ArchivedQuestion(unittest.TestCase):
    def test_total_matches_both_executed_query_and_three_clipped_events(self):
        from dashboard_data import DAYS, build_dashboard
        from report_service import answer
        from sql_runtime import ReadOnlyDB

        events = json.loads((live.BASE / "data/dev_events.json").read_text(encoding="utf-8"))
        archived = live.BASE / "results/2026-12-28/dashboard_live.json"
        data = json.loads(archived.read_text(encoding="utf-8"))
        record = data["report"]
        with ReadOnlyDB(events) as db:
            result = answer(db, record["question"], record["model"])
            self.assertEqual(record["executions"], db.executions)
            self.assertEqual(db.executions, 1)
            self.assertEqual(result, record["result"])
        detail = build_dashboard(events, DAYS[0], DAYS[-1], ["B"], ["等待物料"])
        self.assertEqual(detail, data["detail"])
        self.assertEqual([r["minutes"] for r in detail["timeline"]], [45, 25, 60])
        self.assertEqual(result["columns"], ["minutes"])
        self.assertEqual(result["rows"], [[detail["minutes"]]])
        self.assertEqual(detail["minutes"], 130)


class LiveReportTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, REPORT_SNAPSHOT=str(live.BASE), REPORT_PYTHON="",
                         PYTHONPATH="inherited", HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0")
        env.start()
        self.addCleanup(env.stop)
        runner = patch("live_report.subprocess.run")
        self.run_child = runner.start()
        self.addCleanup(runner.stop)
        example = live.BASE / "results/2026-12-28/example.json"
        self.payload = json.loads(example.read_text(encoding="utf-8"))

    def respond(self, payload):
        self.run_child.return_value = subprocess.CompletedProcess(
            [], 0, json.dumps(payload, ensure_ascii=False), "")

    def test_explicit_configuration_required(self):
        self.assertTrue(live.configured())
        for snapshot, python in (("", ""), (str(live.BASE / "report_service.py"), ""),
                                 (str(live.BASE), str(live.BASE))):
            with self.subTest(snapshot=snapshot, python=python), patch.dict(
                    os.environ, REPORT_SNAPSHOT=snapshot, REPORT_PYTHON=python):
                self.assertFalse(live.configured())
                with self.assertRaises(RuntimeError):
                    live.ask("有几条线？")
        self.run_child.assert_not_called()

    def test_offline_child_single_argument_and_no_environment_changes(self):
        question = '--help & "本周 A 和 C 线" | 合计几分钟？'
        self.payload["question"] = question
        self.respond(self.payload)
        self.assertEqual(live.ask(question), self.payload)
        self.run_child.assert_called_once()
        args, options = self.run_child.call_args
        self.assertEqual(args[0][0], sys.executable)
        self.assertEqual(args[0][-4:], [str(live.BASE / "report_service.py"), str(live.BASE),
                                        "--", question])
        self.assertIs(options["shell"], False)
        self.assertEqual(options["stdin"], subprocess.DEVNULL)
        self.assertEqual(options["timeout"], 180)
        self.assertEqual(options["env"]["PYTHONPATH"], "inherited")
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
            self.assertEqual(options["env"][key], "1")
            self.assertEqual(os.environ[key], "0")

    def test_input_bounds(self):
        for question in ("", " \n", "空\x00字符", "字" * 501, None):
            with self.subTest(question=question), self.assertRaises(ValueError):
                live.ask(question)
        self.run_child.assert_not_called()
        for size in (1, 500):
            self.payload["question"] = "字" * size
            self.respond(self.payload)
            self.assertEqual(live.ask(self.payload["question"]), self.payload)

    def test_nonquery_and_internal_error_redaction(self):
        for action in ("clarify", "write", "refuse", "blocked"):
            self.payload.update(executions=0, result={"action": action, "message": "未执行"})
            if action == "blocked":
                self.payload["result"]["error"] = "private/path"
            self.respond(self.payload)
            data = live.ask(self.payload["question"])
            self.assertEqual(data["result"], {"action": action, "message": "未执行"})

    def test_reject_mismatched_and_malformed_payloads(self):
        for delta in ({"question": "另一问题"}, {"executions": 0}, {"executions": True},
                      {"model": {}}, {"result": {**self.payload["result"], "rows": [[1, 2]]}},
                      {"result": {"action": "write", "message": "未写入"}},
                      {"executions": 0, "result": {"action": "unknown", "message": "未知"}}):
            self.respond({**self.payload, **delta})
            with self.subTest(delta=delta), self.assertRaisesRegex(RuntimeError, "校验失败"):
                live.ask(self.payload["question"])

    def test_errors_do_not_expose_details(self):
        secret = "private/path"
        for response in (subprocess.CompletedProcess([], 1, "", secret),
                         subprocess.CompletedProcess([], 0, secret, ""),
                         subprocess.TimeoutExpired([secret], 180), OSError(secret)):
            self.run_child.side_effect = [response]
            with self.subTest(response=response), self.assertRaises(RuntimeError) as cm:
                live.ask(self.payload["question"])
            self.assertNotIn(secret, str(cm.exception))


if __name__ == "__main__":
    unittest.main()
