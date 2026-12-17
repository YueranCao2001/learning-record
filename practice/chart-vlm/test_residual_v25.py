"""v25 archived trigger, screening and toy CPU factor tests. No candidate generation."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import residual_v25 as r

ROOT = r.V21.parent/"residual-v25"


class ResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = r.inputs(ROOT)
        cls.info = r.metadata(cls.source,"f"*64,0.0)

    def test_locked_inputs(self):
        checks = r.load(r.PLAN)["checksums"]
        self.assertEqual(self.source["development"],checks["source_development"])
        self.assertEqual(self.source["adapters"],checks["sources"])
        self.assertEqual(self.source["dependencies"]["guard-plan-v24.json"],checks["source_plan"])
        self.assertEqual(self.info["coefficients"],{"parent":1,"guard":1,"plain":-1})
        self.assertEqual([self.info[k] for k in ("rank","alpha","projections","parameters")],
                         [24,48,112,9633792])
        self.assertEqual(self.info["artifact_sha256"][r.CONFIG],
                         "944f11fc2b4af49c848c0bf632be2fffb48c6971c73fa408074385b70c19f2f0")

    def test_guard_pass_disables_residual(self):
        accepted = dict(candidate="guard",may_check_transfer=True)
        with patch.object(r.previous,"development",return_value=accepted) as prior:
            with self.assertRaisesRegex(ValueError,"disabled"):
                r.inputs(ROOT)
            prior.assert_called_once_with(ROOT.parent/"guard-v24",True)

    def test_mismatched_archive_and_duplicate_sources(self):
        altered = r.load(ROOT.parent/"guard-v24/scores/dev.json")
        altered["adapters"]["plain"] = altered["adapters"]["guard"]
        with patch.object(r.previous,"development",return_value=altered):
            with self.assertRaisesRegex(ValueError,"development drift"):
                r.inputs(ROOT)
        with patch.dict(r.WEIGHT_PINS,guard=r.WEIGHT_PINS["plain"]), \
                patch.object(r.previous,"development",return_value=r.load(ROOT.parent/"guard-v24/scores/dev.json")):
            with self.assertRaisesRegex(ValueError,"unexpected input weights"):
                r.inputs(ROOT)

    def test_bad_receipt(self):
        for h,v in [(h,0.0) for h in r.WEIGHT_PINS.values()]+[("z"*64,0.0),("f"*64,float("nan")),
                                                              ("f"*64,1.1e-12),("f"*64,-1.0)]:
            with self.subTest(h=h,v=v),self.assertRaises(ValueError):
                r.metadata(self.source,h,v)
        altered = dict(self.info,coefficients={"parent":1,"guard":1,"plain":1})
        original = Path.read_bytes
        path = ROOT/"train/residual/receipt.json"

        def fetch(file):
            return r.encode(altered) if file==path else original(file)

        with patch.object(r,"inputs",return_value=self.source),patch.object(Path,"read_bytes",fetch):
            with self.assertRaisesRegex(ValueError,"changed residual receipt"):
                r.receipt(ROOT,True)

    def test_residual_is_the_only_candidate(self):
        for passed,schema,highest,accepted in ((7,23,4,True),(6,24,4,False),(7,22,4,False),(7,24,3,False)):
            tests = {str(i):dict(passed=i<passed) for i in range(7)}
            record = dict(original=dict(checks=dict(residual=dict(changes=tests,eligible=passed==7))),
                          protection=dict(base=dict(highest=4),residual=dict(schema=schema,highest=highest)),
                          selected="parent")
            single = dict(selected="residual" if accepted else None)
            with self.subTest(passed=passed,schema=schema,highest=highest), \
                    patch.object(r,"receipt",return_value=self.info),patch.object(r,"archive") as save, \
                    patch.object(r,"sha",return_value="b"*64), \
                    patch.object(r,"screen",side_effect=[(record,b"paired"),(single,b"solo")]) as screen:
                result = r.development(ROOT,True)
                self.assertEqual(result["candidate"],"residual")
                self.assertIs(result["may_check_transfer"],accepted)
                self.assertNotIn("selected",result)
                self.assertEqual(set(screen.call_args_list[0].args[0]),{"base","parent","plain","guard","residual"})
                self.assertEqual(set(screen.call_args_list[1].args[0]),{"base","residual"})
                save.assert_called_once_with(ROOT/"scores",{"dev.json":r.encode(result),"dev.jsonl":b"paired"},True)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"use the torch interpreter for CPU toy factors")
    def test_signed_update_and_cross_terms(self):
        import torch

        def factors(a,b):
            return torch.tensor([a],device="cpu"),torch.tensor([b],device="cpu").T

        parts = dict(plain=factors([7.,-3.],[4.,5.]),parent=factors([1.,2.],[3.,4.]),
                     guard=factors([-5.,1.],[2.,4.]))
        a,b = r.combine(parts)
        self.assertEqual((a.shape,b.shape),((3,2),(2,3)))
        self.assertTrue(torch.equal(b@a,torch.tensor([[-35.,20.],[-51.,27.]],device="cpu")))
        self.assertEqual(r.error(parts,a,b),0.0)
        b[:,-1] *= -1
        with self.assertRaisesRegex(ValueError,"effective update mismatch"):
            r.error(parts,a,b)
        del parts["guard"]
        with self.assertRaisesRegex(ValueError,"three factors"):
            r.combine(parts)


if __name__=="__main__":
    unittest.main()
