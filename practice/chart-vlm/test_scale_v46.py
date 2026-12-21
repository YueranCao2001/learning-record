"""In-memory checks for v46 isolation, matched controls and processor receipts."""
from copy import deepcopy
import json
import unittest

from build_scale_v46 import design, inputs, point
from score_scale_v46 import REFERENCE, VIEWS, evaluate, load, validated_rows


class TestScale(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan,cls.visible,cls.protected,cls.recent,cls.labels,cls.series,_,_ = inputs()
        cls.source,_ = design(cls.plan,cls.visible,cls.protected,cls.recent,cls.labels,cls.series)
        cls.adapter = cls.plan["adapter"]
        cls.ref = load(REFERENCE)

    def setUp(self):
        self.cases,self.preds = {},{}
        self.receipt = dict(self.ref,manifest_sha256="manifest",cases=96,adapter_sha256=self.adapter)
        for i,q in enumerate(self.source):
            k = q["case_id"]
            self.cases[k] = dict(q,image_sha256=f"{i//3:064x}")
            self.preds[k] = dict(image_grid_thw=q["grid"],input_tokens=90+384*q["scale"]**2,
                                 generated_tokens=17,output=self.answer(q))

    @staticmethod
    def answer(q,delta=0):
        return json.dumps(dict(answer=q["expected"]+delta,unit=q["unit"]))

    def rows(self):
        return validated_rows(self.cases,self.preds,self.receipt,self.ref,self.adapter,"manifest")

    def test_unseen_pairs_and_native_geometry(self):
        pairs = {tuple(q["operands"]) for q in self.source}
        self.assertEqual(len(pairs),8)
        self.assertFalse(pairs & (self.visible | self.protected | self.recent))
        for q in self.source:
            self.assertNotRegex(q["question"],r"\d")
            self.assertFalse(q["value_labels"])
            self.assertTrue(all(v%q["tick_step"] for v in (q["gap"], *q["operands"])))
        for s in (1,2):
            back = {point(0,v,s)[1]:v for v in range(161)}
            self.assertEqual(len(back),161)
            self.assertTrue(all(back[point(0,v,s)[1]]==v for v in range(161)))

    def test_history_poisoning(self):
        pair = tuple(self.source[0]["operands"])
        args = [self.visible,self.protected,self.recent,self.labels]
        for k,value in enumerate([pair,pair,pair,self.source[0]["labels"][0]]):
            bad = args.copy()
            bad[k] = bad[k] | {value}
            with self.assertRaises(ValueError):
                design(self.plan,*bad,self.series)

    def test_perfect_panel(self):
        rows = self.rows()
        out = evaluate(rows)
        self.assertEqual(out,evaluate(rows[::-1]))
        for v,(_,s) in VIEWS.items():
            self.assertEqual(out["processor"][v]["visual_tokens"],384*s*s)
            self.assertEqual(out["by_view"][v]["direct_given_both"],dict(hits=8,n=8))
            self.assertEqual(out["by_view"][v]["reads"],16)
        self.assertEqual(out["stable"]["all"]["correct_in_every_view"]["all_three"],8)

    def test_paired_losses_and_coincidental_hits(self):
        for k,q in self.cases.items():
            if q["variant"]=="d1" and q["scene"] in (1,2) and q["role"]=="diff":
                self.preds[k]["output"] = self.answer(q,2)
            if q["variant"]=="d2" and q["scene"]==3 and q["role"]!="diff":
                self.preds[k]["output"] = self.answer(q,-1)
        out = evaluate(self.rows())
        self.assertEqual(out["by_view"]["d1"]["direct_given_both"],dict(hits=6,n=8))
        self.assertEqual(out["by_view"]["d2"]["direct_given_both"],dict(hits=7,n=7))
        self.assertEqual(out["by_view"]["d2"]["cancelled"],1)
        self.assertEqual(out["stable"]["all"]["correct_in_every_view"]["all_three"],5)
        self.assertEqual(out["paired"]["resolution_20"]["direct"]["gained"],[1,2])
        self.assertEqual(out["paired"]["density_1x"]["direct"]["lost"],[1,2])
        self.assertEqual(out["paired"]["resolution_20"]["direct"]["minimum"],1)
        self.assertEqual(out["extra_resolution_gain_at_20_vs_8"]["reads"],-2)

    def test_missing_or_constant_wrong_not_stable_correct(self):
        for k,q in self.cases.items():
            if q["scene"]==1:
                self.preds[k]["output"] = "" if q["role"]=="diff" else self.answer(q,3)
        out = evaluate(self.rows())["stable"]["all"]
        self.assertEqual(out["constant_valid"],dict(high=8,low=8,diff=7))
        self.assertEqual(out["correct_in_every_view"]["both"],7)

    def test_receipt_and_sequence_rejection(self):
        for field,bad in (("cases",95),("adapter_sha256",{}),("manifest_sha256","wrong"),
                          ("software",{}),("generation",{})):
            with self.subTest(field=field),self.assertRaises(ValueError):
                validated_rows(self.cases,self.preds,dict(self.receipt,**{field:bad}),
                               self.ref,self.adapter,"manifest")
        self.preds = dict(reversed(self.preds.items()))
        with self.assertRaises(ValueError):
            self.rows()

    def test_resolution_and_length_rejection(self):
        k = next(iter(self.preds))
        good = self.preds[k]
        for field,bad in (("input_tokens",475),("image_grid_thw",[1,64,96]),("generated_tokens",0)):
            self.preds[k] = dict(good,**{field:bad})
            with self.assertRaises(ValueError):
                self.rows()

    def test_unmatched_views_rejected(self):
        rows = self.rows()
        for key,bad in (("question","drift"),("tick_step",4),("scale",1),
                        ("value_labels",True),("image_sha256","duplicate")):
            damaged = deepcopy(rows)
            damaged[3][key] = bad
            with self.assertRaises(ValueError):
                evaluate(damaged)
        for cases in (rows[1:],rows[12:],rows+[rows[0]]):
            with self.assertRaises(ValueError):
                evaluate(cases)


if __name__ == "__main__":
    unittest.main()
