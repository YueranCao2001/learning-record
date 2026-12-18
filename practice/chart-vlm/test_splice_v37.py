"""Check layer and projection choices independently of any model execution."""
import unittest

from splice_v37 import ARMS, LAYOUT, use_donor, receipt, WEIGHTS, CONFIG, PLAN, load


class SpliceTest(unittest.TestCase):
    def test_complementary(self):
        for k in LAYOUT:
            self.assertNotEqual(use_donor(k,"value"),use_donor(k,"attention"))
            self.assertNotEqual(use_donor(k,"early"),use_donor(k,"late"))
        for arm in ARMS:
            self.assertEqual(sum(use_donor(key,arm) for key in LAYOUT),112)

    def test_preserve_pairs(self):
        for k in LAYOUT:
            if "lora_A" in k:
                for arm in ARMS:
                    self.assertEqual(use_donor(k,arm),use_donor(k.replace("lora_A","lora_B"),arm))

    def test_no_unknown(self):
        with self.assertRaisesRegex(ValueError,"unknown"):
            use_donor("other","early")
        with self.assertRaisesRegex(ValueError,"unknown"):
            use_donor(next(iter(LAYOUT)),"other")

    def test_provenance(self):
        plan = load(PLAN)
        a,b = plan["parent"],plan["donor"]
        self.assertEqual(a[CONFIG],b[CONFIG])
        self.assertNotEqual(a[WEIGHTS],b[WEIGHTS])
        for q in (a,b):
            with self.assertRaisesRegex(ValueError,"weights"):
                receipt("late",a,b,q[WEIGHTS])
        self.assertEqual(len(receipt("value",a,b,"1"*64)["copied"]),112)


if __name__=="__main__":
    unittest.main()
