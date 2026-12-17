"""Supervision and order checks on matched training pairs."""
import unittest

from train_triad_v23 import ARMS, compare


def examples():
    cases, runs = {}, {}
    for arm in ARMS:
        cases[arm], logs = [], []
        for scene in range(32):
            for role in ("hl","hm","ml"):
                tag = f"{scene}-{role}"
                view = role if arm=="cross" else "hl"
                cases[arm].append(dict(case_id=tag, scene=scene, role=role, question=tag,
                                        expected=10, operands=[40,30], indices=[0,1], unit="x",
                                        tick_step=20,value_labels=True,chart_type="bar",color="navy",
                                        image_sha256=f"{scene}-{view}"))
                logs.append(dict(case_id=tag,step=len(logs)+1,supervised_tokens=18))
        runs[arm] = dict(step_logs=logs)
    return runs,cases


class TrainingTests(unittest.TestCase):
    def test_equal_budget(self):
        compare(*examples())

    def test_changed_inputs(self):
        for name, replacement in (("operands",[45,35]), ("color","red"), ("question","other"),
                                  ("image_sha256","0-hm")):
            logs, cases = examples()
            cases["triad"][1][name] = replacement
            with self.assertRaises(ValueError):
                compare(logs,cases)

    def test_token_drift(self):
        logs,cases = examples()
        logs["cross"]["step_logs"][23]["supervised_tokens"] += 1
        with self.assertRaises(ValueError):
            compare(logs,cases)

    def test_order_drift(self):
        logs,cases = examples()
        logs["cross"]["step_logs"].reverse()
        with self.assertRaises(ValueError):
            compare(logs,cases)


if __name__ == "__main__":
    unittest.main()
