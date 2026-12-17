"""The shared 32-step prefix must be reproducible before comparing label exposure."""
from pathlib import Path
import unittest

from build_pair_v20 import schedule
from train_pair_v20 import ARMS, compare, inputs


class PrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arms, _ = inputs(Path(__file__).parent/"results/2026-12-17/pair-v20")[1:]

    def records(self):
        return {a:dict(step_logs=[dict(step=i+1, case_id=self.arms[a][idx]["case_id"],
                                       loss=0.25, supervised_tokens=18)
                                   for i,idx in enumerate(schedule())]) for a in ARMS}

    def test_branch(self):
        runs = self.records()
        runs["pair"]["step_logs"][32]["loss"] = 0.1
        compare(runs, self.arms)

    def test_early_divergence(self):
        runs = self.records()
        runs["pair"]["step_logs"][31]["loss"] = 0.1
        with self.assertRaises(ValueError):
            compare(runs, self.arms)

    def test_steps(self):
        runs = self.records()
        runs["repeat"]["step_logs"][44]["supervised_tokens"] = 1
        with self.assertRaises(ValueError):
            compare(runs, self.arms)


if __name__ == "__main__":
    unittest.main()
