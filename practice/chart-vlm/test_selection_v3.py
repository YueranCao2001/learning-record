"""Exercise the registered development screen without training or reading predictions."""

from copy import deepcopy
import unittest

from select_difference_v3 import PLAN, PROJECT, load_json, rank_candidates


class SelectionPolicy(unittest.TestCase):
    def setUp(self):
        self.policy = load_json(PROJECT / "difference-protocol-v2.json")
        self.order = load_json(PLAN)["training"]["order"]
        base = {
            "raw": {"all": {"strict_correct": 2}},
            "formatted": {
                "all": {"strict_correct": 17}, "axis_only_difference": {"strict_correct": 2},
                "difference": {"strict_correct": 7}, "read": {"strict_correct": 6, "answer_correct": 6},
                "numeric": {"unit_correct": 20},
                "probes": {"strict_correct": 18, "answer_correct": 18, "unit_correct": 24},
            },
        }
        self.metrics = {name: deepcopy(base) for name in ["base", *self.order]}

    def qualify(self, name):
        fmt = self.metrics[name]["formatted"]
        for group in ("all", "axis_only_difference", "difference"):
            fmt[group]["strict_correct"] += 1
        return fmt

    def decision(self):
        return rank_candidates(self.metrics, self.order, self.policy)

    def test_format_or_probe_gain_alone_is_insufficient(self):
        self.metrics["control"]["raw"]["all"]["strict_correct"] = 17
        self.metrics["operands"]["formatted"]["probes"]["strict_correct"] = 23
        self.assertIsNone(self.decision()["selected"])

    def test_exact_minimum_and_tie_order(self):
        for arm in reversed(self.order):
            self.qualify(arm)
        result = self.decision()
        self.assertEqual(result["dev_ranking"], self.order)
        self.assertEqual(result["selected"], self.order[0])

    def test_higher_rank_cannot_override_failed_checks(self):
        self.qualify("control")
        higher = self.qualify("operands")
        higher["axis_only_difference"]["strict_correct"] += 1
        higher["read"]["answer_correct"] -= 1
        result = self.decision()
        self.assertEqual(result["dev_ranking"][0], "operands")
        self.assertEqual(result["selected"], "control")

    def test_every_minimum_is_required(self):
        arm = self.qualify("operands")
        limits = self.policy["acceptance"]["minimum_formatted_deltas"]
        self.assertEqual(len(limits), 7)
        for field in limits:
            with self.subTest(field=field):
                group, key = field.split(".")
                arm[group][key] -= 1
                self.assertIsNone(self.decision()["selected"])
                arm[group][key] += 1


if __name__ == "__main__":
    unittest.main()
