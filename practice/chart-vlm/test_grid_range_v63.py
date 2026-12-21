"""Check the exact processor output for every case, including negative controls."""
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import grid_range_v63 as g
from score_prompt_v10 import parse as original_parse
from transfer_layout_v19 import summarize as original_summary

ROOT=Path(__file__).resolve().parent/"results/2026-12-21/range-v63"


class Grid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data=ROOT/"transfer"
        cls.audit=g.load(data/"data/audit.json")
        cls.meta=g.layout_record(ROOT,cls.audit)
        cls.predictions=g.read_cases(data/"base/predictions.jsonl")
        cls.receipt=g.load(data/"base/run-receipt.json")

    def test_original_functions(self):
        self.assertIs(g.parse,original_parse)
        self.assertIs(g.summarize,original_summary)

    def test_full_panel(self):
        self.assertEqual(len(self.predictions),192)
        self.assertEqual(self.meta["images"],32)
        g.check_layout(self.predictions,self.meta,self.receipt)

    def test_old_or_wrong_grid_is_not_accepted(self):
        for wrong in ([1,30,48],[1,32,46],[1,34,48]):
            preds=deepcopy(self.predictions)
            next(iter(preds.values()))["image_grid_thw"]=wrong
            with self.assertRaisesRegex(ValueError,"visual grid"):
                g.check_layout(preds,self.meta,self.receipt)

    def test_changed_input_length(self):
        preds=deepcopy(self.predictions)
        next(iter(preds.values()))["input_tokens"]+=1
        with self.assertRaisesRegex(ValueError,"token counts"):
            g.check_layout(preds,self.meta,self.receipt)

    def test_wrong_order(self):
        with self.assertRaisesRegex(ValueError,"order"):
            g.check_layout(dict(reversed(self.predictions.items())),self.meta,self.receipt)

    def test_other_manifest(self):
        with self.assertRaisesRegex(ValueError,"locked inputs"):
            g.layout_record(ROOT,dict(self.audit,manifest="different"))

    def test_geometry(self):
        with self.assertRaisesRegex(ValueError,"locked inputs"):
            g.layout_record(ROOT,dict(self.audit,geometry=dict(canvas=[752,494])))

    def test_digest(self):
        with patch.object(g,"GRID_SHA","different"),self.assertRaisesRegex(ValueError,"receipt"):
            g.layout_record(ROOT,self.audit)


if __name__=="__main__":
    unittest.main()
