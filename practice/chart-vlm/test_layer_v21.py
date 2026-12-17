"""Control the layer intervention and the original acceptance rule without CUDA."""
import unittest
from copy import deepcopy
from pathlib import Path

from layer_v21 import ARMS, KEYS, affected, load
from transfer_layout_v19 import authorize
from transfer_layer_v21 import relation, variations


class LayerTests(unittest.TestCase):
    def test_disjoint_masks(self):
        early, late = [{k for k in KEYS if affected(k,a)} for a in ARMS]
        self.assertEqual(len(early),56)
        self.assertEqual(len(late),56)
        self.assertFalse(early & late)
        self.assertEqual(early|late,{k for k in KEYS if ".lora_B." in k})
        self.assertTrue(all(int(k.split(".layers.")[1].split(".")[0])>=14 for k in late))

    def test_wrong_mask(self):
        with self.assertRaises(ValueError):
            affected("other.weight","late")
        with self.assertRaises(ValueError):
            affected(next(iter(KEYS)),"unregistered")

    def test_preserve_strata(self):
        for triple in ((63,61,55),(55,48,39),(35,28,25)):
            hi,middle,lo = triple
            goals = [relation(x,10) for x in (hi-middle,middle-lo,hi-lo)]
            options = list(variations(triple,10))
            self.assertTrue(options)
            for _,first,second in options:
                self.assertEqual([relation(x,10) for x in (first,second,first+second)],goals)

    def test_protections(self):
        arc = Path(__file__).parent/"results/2026-12-17/layer-v21"
        result = load(arc/"scores/dev.json")
        self.assertEqual(authorize(result,"late"), result["adapters"]["late"])
        for field, damaged in (("highest",3),("schema",22)):
            changed = deepcopy(result)
            changed["protection"]["late"][field] = damaged
            with self.assertRaises(ValueError):
                authorize(changed,"late")


if __name__=="__main__":
    unittest.main()
