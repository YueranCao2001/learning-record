"""Checks on the endpoint and the failed transfer stop."""
from pathlib import Path
import unittest

from depth_v22 import receipt, load
from layer_v21 import KEYS
from transfer_layout_v19 import authorize


class DepthTests(unittest.TestCase):
    source = Path(__file__).parent/"results/2026-12-17/depth-v22"

    def test_no_transfer(self):
        dev = load(self.source/"scores/dev.json")
        with self.assertRaises(ValueError):
            authorize(dev,"front")

    def test_coverage(self):
        stored = load(self.source/"receipt.json")
        zeroed = stored["zeroed"]
        self.assertEqual(len(set(zeroed)),56)
        self.assertEqual(len(set(KEYS)-set(zeroed)),168)
        self.assertTrue(all(".lora_B." in k and int(k.split(".layers.")[1].split(".")[0]) >= 14
                            for k in zeroed))

    def test_no_alias(self):
        src = load(self.source/"receipt.json")["source"]
        with self.assertRaises(ValueError):
            receipt(src, src["adapter_model.safetensors"])


if __name__=="__main__":
    unittest.main()
