"""Structural and functional controls for the preregistered adapter transformations."""
from collections import Counter
import unittest

from balance_v36 import SCALES, LAYOUT, factor, receipt, WEIGHTS, CONFIG, PLAN, load


class BalanceTest(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(len(LAYOUT),224)
        for arm in SCALES:
            self.assertTrue(all(factor(key,arm)==1 for key in LAYOUT if ".lora_A." in key))
            count = Counter(factor(key,arm) for key in LAYOUT)
            n = 56 if arm in ("qk","vo") else 112
            self.assertEqual(count[1],224-n)

    def test_two_projection_families(self):
        for key in LAYOUT:
            if ".lora_A." in key:
                continue
            belongs = "q_proj" in key or "k_proj" in key
            self.assertEqual(factor(key,"qk"),0.5 if belongs else 1)
            self.assertEqual(factor(key,"vo"),1 if belongs else 0.5)
            self.assertEqual(factor(key,"half"),0.5)
            self.assertEqual(factor(key,"mild"),0.75)

    def test_invalid_source(self):
        for key,arm in [("unknown","half"), (next(iter(LAYOUT)),"unknown")]:
            with self.assertRaisesRegex(ValueError,"unknown"):
                factor(key,arm)

    def test_no_parent_as_variant(self):
        parent = load(PLAN)["parent"]
        with self.assertRaisesRegex(ValueError,"weights"):
            receipt("half",parent,parent[WEIGHTS])

    def test_configuration_retained(self):
        parent = load(PLAN)["parent"]
        info = receipt("vo",parent,"a"*64)
        self.assertEqual(info["artifact_sha256"][CONFIG],parent[CONFIG])
        self.assertEqual(len(info["scaled"]),56)


if __name__=="__main__":
    unittest.main()
