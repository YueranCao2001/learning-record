"""CPU-only checks for non-promotable format rehearsal."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from build_point_v18 import P, design, lines
import recover_point_v18 as rec


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        arms,_ = design()
        cls.source = arms
        for arm in ("point","difference"):
            for q in arms[arm]:
                q["image_sha256"] = q["image_path"]

    def test_metadata_only_selection(self):
        fields = ("split","offset","scene","high_rank","chart_type","moving")
        rows = [{k:q[k] for k in fields} for q in self.source["point"] if q.get("offset")==0]
        self.assertEqual(rec.select_scenes(rows[::-1]),(1,2,16,18))
        for q in rows:
            q["moving"] = "low"
        with self.assertRaisesRegex(ValueError,"balanced"):
            rec.select_scenes(rows)

    def test_identical_chart_order_and_rehearsal(self):
        scenes,arms = rec.subset(self.source["point"],self.source["difference"])
        a,b = arms["readback"],arms["mixed"]
        self.assertEqual([r["case_id"] for r in a],[r["case_id"] for r in b])
        self.assertEqual([r["image_sha256"] for r in a],[r["image_sha256"] for r in b])
        self.assertEqual([(r["scene"],r["offset"]) for r in a[:8]],
                         [(i,d) for i in scenes for d in (0,1)])
        self.assertEqual(a[8:],b[8:])
        self.assertEqual(a[8:],self.source["point"][-8:])
        self.assertEqual([r["task"] for r in a],["read"]*8+["highest"]*8)
        self.assertEqual([r["task"] for r in b],["difference"]*8+["highest"]*8)

    def test_reject_changed_input(self):
        for i,key,value in ((0,"split","dev"),(0,"image_sha256","different"),(0,"expected",-1),
                            (1,"offset",5),(-1,"question","changed"),(1,"color","new")):
            rows = deepcopy(self.source["difference"])
            rows[i][key] = value
            with self.subTest(i=i,key=key),self.assertRaises(ValueError):
                rec.subset(self.source["point"],rows)

    def test_wrong_parent_rejected(self):
        parent = dict(model_id="m",revision="revision",weight_sha256="hash",execution={},
                      lora={},trainable_parameters=7,artifact_sha256={"weights":"abc"},
                      parameter_sha256_after="actual")
        plan = dict(wrapper="wrapper")
        record = dict(parent,arm="readback",plan="sha",wrapper="wrapper",response="multiline",
                      target="sha",optimizer_restarted=True,parent=parent["artifact_sha256"],
                      parameter_sha256_before="wrong")
        context = parent,{"readback":[{"case_id":"item"}]},plan
        with patch.object(rec,"check_training",return_value=record),patch.object(rec,"sha",return_value="sha"):
            with self.assertRaisesRegex(ValueError,"parent"):
                rec.receipt(P,"readback",True,context)
            record["parameter_sha256_before"] = "actual"
            self.assertEqual(rec.receipt(P,"readback",True,context),record)

    def test_never_promote_even_when_original_checks_pass(self):
        report = dict(selected="mixed",original={"selected":"mixed","checks":{"mixed":{"eligible":True}}},
                      protection={"mixed":{"highest":4,"schema":23}})
        paired = lines([dict(probe=False,task="highest",outputs={
            "mixed":dict(raw="correct" if i else "invalid_json",strict="correct")}) for i in range(4)])
        result = rec.diagnostics(report,paired)
        self.assertNotIn("selected",result)
        self.assertNotIn("selected",result["original"])
        self.assertTrue(result["original"]["checks"]["mixed"]["eligible"])
        self.assertEqual(result["raw_highest"]["mixed"],3)
        self.assertEqual(result["protection"]["mixed"]["highest"],4)
        self.assertFalse(result["may_check_transfer"])
        self.assertIsNone(result["candidate"])


if __name__=="__main__":
    unittest.main()
