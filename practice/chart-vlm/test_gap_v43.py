"""Boundary tests for the paired short and wide training trial."""
from collections import Counter
from copy import deepcopy
import unittest

from build_gap_v43 import GAPS, allocate, design, prior
from score_gap_v43 import PLAN, STOPS, schedule
from transfer_layout_v19 import load


class GapTrial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.visible, cls.blocked, cls.series, _, _ = prior()
        cls.data, cls.targets = design(cls.visible,cls.blocked,cls.series)
        cls.plan = load(PLAN)

    def test_unique_targets(self):
        self.assertEqual(len(self.targets),64)
        self.assertFalse(self.targets & self.blocked)
        self.assertEqual(Counter(a-b for a,b in self.targets),{k:4 for k in GAPS})
        self.assertFalse({tuple(q["values"]) for q in self.data} & self.series)

    def test_annotated_pair(self):
        for i in range(0,256,4):
            a,b,hi,lo = self.data[i:i+4]
            for key in ("scene","tick_step","chart_type","values","expected","unit","question","operands"):
                self.assertEqual(a[key],b[key])
            self.assertEqual([q["value_labels"] for q in (a,b,hi,lo)],[False,True,False,False])
            self.assertEqual(a["image_path"],hi["image_path"])
            self.assertEqual(a["image_path"],lo["image_path"])
            self.assertNotEqual(a["image_path"],b["image_path"])
            self.assertEqual(a["operands"],[hi["expected"],lo["expected"]])
            self.assertEqual(a["expected"],hi["expected"]-lo["expected"])

    def test_explicit_failure_on_exhaustion(self):
        with self.assertRaisesRegex(ValueError,"cannot fill"):
            allocate(set(),{(i+1,i) for i in range(80)})

    def test_schedule(self):
        trial=list(schedule(self.data,self.plan))
        self.assertEqual(len(trial),256)
        self.assertEqual(STOPS,self.plan["stops"])
        for start in range(0,len(trial),16):
            first=[pair[0] for _,pair in trial[start:start+16:2]]
            self.assertEqual(len({(q["band"],q["tick_step"],q["chart_type"]) for q in first}),8)
        self.assertEqual(set(Counter(q["case_id"] for _,pair in trial for q in pair).values()),{2})
        self.assertEqual(trial,list(schedule(self.data,self.plan)))

    def test_wrong_group(self):
        rows=deepcopy(self.data)
        rows[1]["scene"]+=1
        with self.assertRaisesRegex(ValueError,"role or scene"):
            list(schedule(rows,self.plan))

    def test_bad_role(self):
        rows=deepcopy(self.data)
        rows[1],rows[2]=rows[2],rows[1]
        with self.assertRaisesRegex(ValueError,"role or scene"):
            list(schedule(rows,self.plan))


if __name__=="__main__":
    unittest.main()
