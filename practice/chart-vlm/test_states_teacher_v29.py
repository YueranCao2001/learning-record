"""Check that geometry, first-token scores and generated answers remain separate."""
from copy import deepcopy
import unittest

from states_teacher_v29 import DIGITS, MODELS, item, summarize


def example():
    q = dict(case_id="example",expected=100,observed=dict(parent=90,plain=100,align=90))
    raw = {k:dict(student_norm=1.,teacher_norm=1.,dot=.5,
                 logits=[0.,2.]+[0.]*7+[1.],top=DIGITS[1]) for k in MODELS}
    raw["align"].update(dot=.9,logits=[0.,0.]+[0.]*7+[3.],top=DIGITS[9])
    return q,raw


class Geometry(unittest.TestCase):
    def test_forward_disagrees_with_actual_generation(self):
        q,row = example()
        s = item(q,row)
        self.assertTrue(s["parent"]["mismatch"])
        self.assertFalse(s["parent"]["correct"])
        self.assertEqual(s["parent"]["margin"],1.)
        self.assertEqual(s["align"]["margin"],-3.)
        result = summarize([s])
        self.assertEqual(result["models"]["parent"]["hits"],0)
        self.assertEqual(result["models"]["parent"]["disagreements"],["example"])
        self.assertEqual(result["align_vs"]["plain"]["closer_and_smaller_margin"],1)
        self.assertEqual(result["align_vs"]["plain"]["closer_and_lost"],["example"])

    def test_wrong_teacher_invalid_cosine_or_digit(self):
        q,row = example()
        for change in (dict(teacher_norm=2.),dict(dot=2.),dict(top=DIGITS[0]),
                       dict(dot=float("nan")),dict(logits=[0.]*9)):
            changed = deepcopy(row)
            changed["align"].update(change)
            with self.assertRaises(ValueError):
                item(q,changed)

    def test_identical_distances_do_not_count_as_progress(self):
        q,row = example()
        row["align"]["dot"] = .5
        self.assertEqual(summarize([item(q,row)])["align_vs"]["plain"]["closer"],0)


if __name__=="__main__":
    unittest.main()
