"""Distinguish absolute, relative and paired changes without relaxing strict scoring."""
import unittest
from xml.etree import ElementTree as ET

from scale_teacher_v29 import bins, error, plot, stats


def case(i,step,gap):
    return dict(task="difference",case_id=str(i),scene=i//3,expected=gap,tick_step=step,operands=[gap+30,30],
                outputs={"align":dict(formatted=dict(status="correct",observed=gap,unit_correct=True))})


class GapCoverage(unittest.TestCase):
    def test_absolute_and_relative_cutoffs(self):
        self.assertTrue(bins(case(0,20,10))["sub_tick"])
        self.assertFalse(bins(case(0,10,10))["sub_tick"])
        self.assertTrue(bins(case(0,10,10))["below_training_min"])
        self.assertFalse(bins(case(0,20,20))["below_training_min"])
        self.assertTrue(bins(case(0,20,21))["partial"])
        with self.assertRaises(ValueError):
            bins(dict(case(0,10,12),expected=13))

    def test_aggregate_and_svg(self):
        rows = [case(i,10 if i%2 else 20,10) for i in range(48)]
        for r,delta in zip(rows,(-1,1,1)):
            r["outputs"]["align"]["formatted"].update(status="wrong_numeric",observed=10+delta)
        r = rows[3]
        r["outputs"]["align"]["formatted"].update(status="wrong_unit",unit_correct=False)
        panel = stats(rows,{(20,10)})
        self.assertEqual(panel["same_step_and_gap"],24)
        self.assertEqual(panel["sub_tick"]["n"],24)
        self.assertEqual(panel["all"]["series"],16)
        self.assertEqual(panel["all"]["models"]["align"],dict(under=1,over=2,correct=44,invalid=1))
        chart = plot({k:panel for k in ("training","pilot","axis","labels")})
        self.assertEqual(ET.fromstring(chart).attrib["width"],"840")
        with self.assertRaises(ValueError):
            stats(rows[:-1]+rows[:1],set())

    def test_invalid_read_cannot_be_a_hit(self):
        row = case(0,20,10)
        row["outputs"]["align"]["formatted"]["unit_correct"] = False
        with self.assertRaises(ValueError):
            error(row,"align")


if __name__=="__main__":
    unittest.main()
