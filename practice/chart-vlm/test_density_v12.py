"""Input matching and decision-boundary tests; no GPU, model or local images required."""
from copy import deepcopy
import unittest

from audit_density_v12 import endpoints, exposure
from build_density_v12 import DAY, design, histories, panel, read, validate, verify
from score_density_v12 import decision, PIN, PLAN, sha


class PairedRehearsal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arms = design()

    def test_registered_inputs(self):
        self.assertEqual(sha(PLAN),PIN)
        self.assertEqual(verify(DAY/"density-v12/data")[1]["short"],
                         {"control":5, "ten":9, "twenty":9, "both":13})

    def test_recoverable_pairs_disjoint(self):
        old = panel.historical_pairs([r for f in histories() for r in read(f)])
        values = {tuple(r["operands"]) for rows in self.arms.values() for r in rows if r["value_labels"]}
        self.assertEqual(len(values),24)
        self.assertFalse(values & old)

    def test_alignment_and_digits(self):
        for arm,expected in (("ten",4), ("twenty",0), ("both",4)):
            changes = 0
            for a,b in zip(self.arms["control"],self.arms[arm],strict=True):
                self.assertEqual((a["image_path"],a["values"]), (b["image_path"],b["values"]))
                changes += len(str(a["expected"]))-len(str(b["expected"]))
            self.assertEqual(changes,expected)

    def test_swapping_an_image_is_rejected(self):
        bad = deepcopy(self.arms)
        row = next(r for r in bad["ten"] if r["value_labels"])
        row["image_path"] = "images/another.png"
        with self.assertRaises(ValueError):
            validate(bad)

    def test_no_promotion_by_pooled_score_or_diagnostic_control(self):
        stats = {k:dict(correct=dict(base=15,both=15,ten=25),control_to_both=dict(net=1))
                 for k in ("axis","labels","probes","short","axis_short","labels_short")}
        self.assertTrue(decision(stats,True)["allow_regression"])
        self.assertFalse(decision(stats,False)["allow_regression"])
        stats["axis"]["correct"]["both"] -= 1
        stats["labels"]["correct"]["both"] += 5
        report = decision(stats,True)
        self.assertTrue(report["descriptive_support"])
        self.assertFalse(report["allow_regression"])
        stats["axis_short"]["control_to_both"]["net"] = -1
        self.assertFalse(decision(stats,True)["descriptive_support"])

    def test_slots_match_and_training_exposure_differs(self):
        report = exposure(DAY/"density-v12")
        self.assertEqual(set(report["equal_to_parent"].values()),{48})
        slots = report["slots"]
        for step,delta in (("10",4),("20",0)):
            self.assertEqual(slots["control"][step]["steps"],slots["both"][step]["steps"])
            self.assertEqual(slots["control"][step]["tokens"]-slots["both"][step]["tokens"],delta)

    def test_common_subset_excludes_both_edges_of_misread_point(self):
        rows = panel.design()
        for r in rows:
            r["outputs"] = {k:{"correct":True} for k in ("base",*self.arms)}
        rows[4]["outputs"]["ten"]["correct"] = False
        rows[0]["outputs"]["both"]["correct"] = False
        report = endpoints(rows)
        self.assertEqual(report["all"]["common"],94)
        self.assertEqual(report["labels"]["common"],48)
        self.assertEqual(report["all"]["models"]["both"]["correct_on_common"],93)
        self.assertEqual(report["all"]["models"]["both"]["endpoints_exact"],96)


if __name__=="__main__":
    unittest.main()
