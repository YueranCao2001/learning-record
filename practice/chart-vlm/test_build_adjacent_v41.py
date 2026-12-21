import unittest

from build_adjacent_v41 import (REGIMES, STEPS, audit, candidates, design, inventory, inverse,
                                new_labels, solve, triples, y_at)


class PanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.visible, cls.targets, labels, series, _, cls.history = inventory()
        cls.rows = design(cls.visible, cls.targets, labels, series, 411221)

    def test_no_possible_strict_ten(self):
        for g, d in REGIMES:
            self.assertFalse(candidates(10, g, d, self.visible))
        self.assertIsNone(solve(STEPS, REGIMES, self.visible, self.visible))

    def test_no_old_labels(self):
        with self.assertRaisesRegex(ValueError, "reused label"):
            new_labels({"柳岸站"})

    def test_inverse(self):
        for step in STEPS:
            decode = inverse(step)
            for value in range(8*step+1):
                self.assertEqual(decode[y_at(value, step)], value)
        with self.assertRaisesRegex(ValueError, "inverted"):
            inverse(35)

    def test_interventions_preserve_rank_prompts_and_fixed_points(self):
        self.assertEqual(len(self.rows), 216)
        self.assertEqual(len({q["case_id"] for q in self.rows}), 216)
        self.assertEqual(len({q["image_id"] for q in self.rows}), 72)
        for i in range(0, len(self.rows), 9):
            r = self.rows[i:i+9]
            self.assertEqual([q["role"] for q in r], ["high", "low", "diff"]*3)
            self.assertEqual(len({q["question"] for q in r}), 3)
            self.assertEqual(len({q["color"] for q in r}), 1)
            h,l = r[2]["indices"]
            self.assertEqual(abs(h-l), 1)
            for j,k,sign in ((3,h,1), (6,l,-1)):
                before,after = r[0]["values"], r[j]["values"]
                self.assertEqual([(idx,b-a) for idx,(a,b) in enumerate(zip(before,after)) if a!=b],
                                 [(k,sign*r[0]["delta"])])
                self.assertEqual(sorted(range(5), key=before.__getitem__), sorted(range(5), key=after.__getitem__))
                self.assertEqual(r[j+2]["expected"], r[2]["expected"]+r[0]["delta"])
            self.assertEqual({tuple(q["operands"]) for q in r[2::3]},
                             triples(r[1]["expected"],r[2]["expected"],r[2]["delta"]))

    def test_balanced_and_disjoint(self):
        details = audit(self.rows, self.visible, self.targets)
        self.assertFalse(details["30"]["earlier_visible"])
        for step in STEPS:
            for kind in ("bar", "line"):
                group = [(q["expected"],q["delta"]) for q in self.rows if q["variant"] == "anchor" and
                         q["role"]=="diff" and q["tick_step"]==step and q["chart_type"]==kind]
                self.assertEqual(tuple(group), REGIMES)
        all_pairs = {tuple(q["operands"]) for q in self.rows if q["role"]=="diff"}
        self.assertEqual(len(all_pairs),72)
        self.assertFalse(all_pairs & self.targets)

    def test_later_exposure_vetoes_replay(self):
        pair = tuple(self.rows[2]["operands"])
        with self.assertRaisesRegex(ValueError, "pair reuse"):
            audit(self.rows,self.visible,self.targets | {pair})
        strict = tuple(self.rows[-1]["operands"])
        with self.assertRaisesRegex(ValueError, "strict overlap"):
            audit(self.rows,self.visible | {strict},self.targets)


if __name__ == "__main__":
    unittest.main()
