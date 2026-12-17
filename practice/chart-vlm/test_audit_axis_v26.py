"""Read-only v23 and v25 fixtures plus synthetic v26 attribution checks."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET
import unittest

import audit_axis_v26 as a


class AxisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.ids, cls.parent, _, scores, _ = a.panels()
        # Copies only for testing the joins. These are not v26 model predictions.
        for table in scores.values():
            for name in a.ARMS:
                table.setdefault(name,table["base"])
        cls.rows = a.join(cls.cases,cls.ids,scores)
        cls.stats = a.statistics(cls.rows)

    def test_real_base(self):
        read = self.stats["paired"]["read"]["base"]
        gap = self.stats["paired"]["difference"]["base"]
        for results,expected in ((read,(7,6,4,3,2,28,16)),(gap,(5,3,1,4,2,33,14))):
            self.assertEqual((results["eight"]["correct"],results["ten"]["correct"],results["both_correct"],
                              results["eight_only"],results["ten_only"],results["stable_wrong"],
                              results["changed_numbers"]),expected)
        self.assertEqual(read["eight"]["near_n"],10)
        self.assertEqual([read[k]["near_off_one"] for k in ("eight","ten")],[10,9])
        self.assertEqual([read[k]["off_one"] for k in ("eight","ten")],[25,25])
        self.assertEqual(gap["eight"]["near_n"],3)
        self.assertEqual(self.stats["annotated"]["all"]["correct"]["base"],29)
        for key in ("read","difference"):
            for field in ("n","both_correct","stable_wrong","changed_numbers"):
                self.assertEqual(self.stats["paired"][key]["base"][field],
                                 sum(self.stats["paired"][f"{key}_{step}"]["base"][field] for step in (10,20)))

    def test_bijection_and_render_fields(self):
        for field,value in (("values",[0]*5),("original_case","missing"),("top_tick",80),
                            ("question","changed"),("unit","wrong")):
            ten = deepcopy(self.cases["ten"])
            next(iter(ten.values()))[field] = value
            with self.subTest(field=field),self.assertRaises(ValueError):
                a.paired_ids(self.cases["eight"],ten)
        with patch.object(a,"TEN","0"*64),self.assertRaisesRegex(ValueError,"panel drift"):
            a.panels()

    def test_invalid_and_unit_errors_are_never_stable_numbers(self):
        def item(x,y,expected,key):
            def one(value):
                return {"outputs":{"axis":{"formatted":dict(observed=value,unit_correct=type(value) is int,
                        status="correct" if value==expected else "wrong_numeric")}}}
            return dict(one(x),ten=one(y),case_id=key,expected=expected,tick_step=10)
        rows = [item(8,8,9,"same"),item(7,5,6,"change"),item(None,None,10,"invalid"),
                item(1,0,1,"zero"),item(21,21,21,"correct"),item(29,29,30,"unit")]
        rows[-1]["ten"]["outputs"]["axis"]["formatted"].update(unit_correct=False,status="wrong_unit")
        results = a.compare(rows,"axis")
        self.assertEqual(results["both_correct_ids"],["correct"])
        self.assertEqual(results["stable_wrong_ids"],["same"])
        self.assertEqual(results["changed_ids"],["change","zero"])
        self.assertEqual(results["comparable"],4)
        self.assertEqual(results["ten"]["near_n"],5)
        self.assertEqual(results["ten"]["off_one"],3)
        self.assertEqual(results["ten"]["near_off_one"],2)
        rows[0]["outputs"]["axis"]["formatted"]["status"] = "correct"
        with self.assertRaisesRegex(ValueError,"invalid strict flag"):
            a.compare(rows,"axis")

    def test_axis_minus_repeat_and_label_damage(self):
        rows = deepcopy(self.rows)
        restored = next(q for q in rows if q["case_id"]=="triangle-v23-10-a-m")
        original = restored["outputs"]["axis"]
        self.assertNotEqual(original["formatted"]["status"],"correct")
        restored["outputs"]["axis"] = restored["ten"]["outputs"]["base"]
        damaged = next(q for q in rows if q["value_labels"] and q["task"]=="difference"
                       and q["outputs"]["base"]["formatted"]["status"]=="correct")
        damaged["outputs"]["axis"] = deepcopy(damaged["outputs"]["axis"])
        damaged["outputs"]["axis"]["formatted"].update(status="wrong_numeric",observed=999)
        stats = a.statistics(rows)
        self.assertEqual(stats["primary"]["net"],1)
        self.assertEqual(stats["primary"]["gained_ids"],[restored["case_id"]])
        self.assertEqual(stats["primary"]["by_scene"]["10"],1)
        self.assertEqual(stats["annotated"]["all"]["changes"]["base_to_axis"]["lost_ids"],[damaged["case_id"]])
        self.assertEqual(self.stats["primary"]["net"],0)

    def test_model_binding(self):
        root = Path("fake-root")
        dev = dict(candidate="axis",plan=a.PLAN,adapters=dict(parent=self.parent,
                   repeat=self.parent,axis=self.parent))
        original = Path.read_bytes
        def fetch(path):
            return a.encode(dev) if path==root/"scores/dev.json" else original(path)
        with patch.object(Path,"read_bytes",fetch),self.assertRaisesRegex(ValueError,"unexpected models"):
            a.report(root,dev)

    def test_static_chart(self):
        image = a.plot(self.stats)
        self.assertEqual(image,a.plot(deepcopy(self.stats)))
        text = "".join(ET.fromstring(image).itertext())
        self.assertIn("近刻度 10 题",text)
        self.assertIn("近刻度 3 题",text)
        bad = deepcopy(self.stats)
        bad["paired"]["read"]["axis"]["both_correct"] += 1
        with self.assertRaisesRegex(ValueError,"inconsistent scale chart"):
            a.plot(bad)


if __name__=="__main__":
    unittest.main()
