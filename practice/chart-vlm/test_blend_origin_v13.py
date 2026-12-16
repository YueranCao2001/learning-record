"""Metadata tests run without PyTorch. Use the model interpreter for the toy factor check."""
import importlib.util
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import blend_origin_v13 as blend


class MidpointTests(unittest.TestCase):
    def test_structure(self):
        expected = dict(blend.load(blend.SOURCE),r=16,lora_alpha=32)
        self.assertEqual(blend.config(16),expected)
        self.assertEqual(len(blend.layout(16)),224)
        self.assertEqual(sum(math.prod(v) for v in blend.layout(16).values()),6422528)

    def test_reject_nonstandard_rank(self):
        with self.assertRaises(ValueError):
            blend.config(4)

    def test_promoted_restart_blocks_branch(self):
        with patch.object(blend,"development",return_value={"may_check_transfer":True}):
            with self.assertRaisesRegex(ValueError,"midpoint disabled"):
                blend.sources(Path("unused"))

    def test_metadata_rejects_wrong_digest_or_error(self):
        source = {"adapters":[{blend.WEIGHTS:a*64} for a in ("a","b")]}
        row = blend.metadata(source,"c"*64,0.0)
        self.assertEqual(row["coefficients"],[0.5,0.5])
        for digest,error in (("a"*64,0.0),("not-a-digest",0.0),("c"*64,float("nan")),("c"*64,0.01)):
            with self.assertRaises(ValueError):
                blend.metadata(source,digest,error)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"use model interpreter for the CPU toy test")
    def test_effective_update_avoids_cross_terms(self):
        import torch
        a = torch.tensor([[1.,2.]])
        b = torch.tensor([[3.],[4.]])
        c = torch.tensor([[2.,1.]])
        d = torch.tensor([[5.],[6.]])
        x,y = blend.midpoint(a,b,c,d)
        self.assertTrue(torch.equal(2*(y@x),b@a+d@c))
        self.assertFalse(torch.equal(y@x,((b+d)*0.5)@((a+c)*0.5)))


if __name__=="__main__":
    unittest.main()
