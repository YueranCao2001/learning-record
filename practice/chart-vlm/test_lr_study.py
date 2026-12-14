"""Regression tests for comparisons across matched v3 learning rates."""

from copy import deepcopy
import unittest

from compare_release import load_json
from select_lr_study import ARCHIVE, compare_schedule, shared_reads, verify_reference


class RateStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        verify_reference()
        cls.reference = load_json(ARCHIVE / "train/control/train-receipt.json")

    def test_learning_rate_is_allowed_to_change(self):
        run = deepcopy(self.reference)
        run["optimizer"]["lr"] = 2e-6
        compare_schedule(run, self.reference)

    def test_sample_swap_is_rejected(self):
        run = deepcopy(self.reference)
        steps = run["step_logs"]
        steps[0]["case_id"], steps[1]["case_id"] = steps[1]["case_id"], steps[0]["case_id"]
        with self.assertRaises(ValueError):
            compare_schedule(run, self.reference)

    def test_equal_token_total_can_hide_unmatched_examples(self):
        run = deepcopy(self.reference)
        run["step_logs"][0]["supervised_tokens"] += 1
        run["step_logs"][1]["supervised_tokens"] -= 1
        with self.assertRaises(ValueError):
            compare_schedule(run, self.reference)

    def test_different_start_is_rejected(self):
        run = {**self.reference, "parameter_sha256_before": "0" * 64}
        with self.assertRaises(ValueError):
            compare_schedule(run, self.reference)

    def test_direct_comparison_uses_only_common_reads_and_keeps_pairs(self):
        def output(exact, correct):
            return {"diagnosis": {"both_read_exact": exact},
                    "formatted": {"status": "correct" if correct else "wrong_numeric"}}

        cases = {key: {"task": "difference", "pair_id": key[0]} for key in ("1a", "1b", "2a", "2b")}
        before = {key: output(key != "2b", False) for key in cases}
        after = {key: output(key != "2a", True) for key in cases}
        result = shared_reads(before, after, cases)
        self.assertEqual(result["gains"], ["1a", "1b"])
        self.assertEqual(result["pairs"], 1)
        self.assertEqual((result["strict_before"], result["strict_after"]), (0, 2))
        self.assertEqual(shared_reads({}, {}, {})["cases"], [])


if __name__ == "__main__":
    unittest.main()
