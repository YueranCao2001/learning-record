"""Check adjacent training without opening any evaluation or test-set images."""
import importlib.util
import math
import unittest
from copy import deepcopy

from build_small_fit import order
from train_adjacent import PROBE, neighbors, prepare, ranking


class PairingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.fit, _, cls.previous, cls.targets = prepare()

    def test_order_and_auxiliary_coverage(self):
        self.assertEqual(len(self.targets), 16)
        steps = list(order(self.fit))
        self.assertEqual(steps, [r["case_id"] for r in self.previous["step_logs"]])
        self.assertEqual(sum(key in self.targets for key in steps), 64)
        for key, row in self.fit.items():
            self.assertEqual(key in self.targets, key.endswith("-" + row["target_role"]))
            if key in self.targets:
                other = self.targets[key]
                self.assertEqual(self.targets[other], key)
                self.assertEqual(self.fit[other]["variant"][1], "0")

    def test_no_change_to_second_question_or_prefix(self):
        case = self.fit[PROBE[0]]
        for field, value in [("question", "changed"), ("unit", "wrong"),
                             ("image_sha256", case["image_sha256"]),
                             ("expected", 53), ("split", "dev")]:
            with self.subTest(field=field):
                fit = deepcopy(self.fit)
                fit[PROBE[1]][field] = value
                with self.assertRaises(ValueError):
                    neighbors(fit)
        fit = deepcopy(self.fit)
        fit["train-point-03-00-low"]["expected"] = 40
        fit["train-point-03-10-low"]["expected"] = 39
        with self.assertRaisesRegex(ValueError, "prefix"):
            neighbors(fit)


@unittest.skipUnless(importlib.util.find_spec("torch"), "run in the training environment for CPU gradients")
class RankingTests(unittest.TestCase):
    def test_gradient_sign_and_scope(self):
        import torch

        logits = torch.arange(40, dtype=torch.float32, requires_grad=True)
        for gold, neighbor in ((1, 2), (2, 1), (9, 8)):
            with self.subTest(gold=gold):
                logits.grad = None
                scores, loss = ranking(logits, gold, neighbor)
                self.assertEqual(scores.tolist(), [15.0 + gold, 15.0 + neighbor])
                self.assertAlmostEqual(loss.item(), math.log1p(math.exp(neighbor - gold)), places=6)
                loss.backward()
                self.assertEqual(torch.count_nonzero(logits.grad).item(), 2)
                self.assertLess(logits.grad[15 + gold].item(), 0)
                self.assertGreater(logits.grad[15 + neighbor].item(), 0)
                self.assertEqual(logits.grad.sum().item(), 0)

    def test_equal_logits_extreme_gap_and_bad_indices(self):
        import torch

        logits = torch.zeros(32, dtype=torch.bfloat16)
        self.assertAlmostEqual(ranking(logits, 1, 0)[1].item(), math.log(2))
        logits[15] = 1000
        self.assertEqual(ranking(logits, 1, 0)[1].item(), 1000)
        for pair in ((1, 1), (-1, 3), (4, 10)):
            with self.assertRaises(ValueError):
                ranking(logits, *pair)


if __name__ == "__main__":
    unittest.main()
