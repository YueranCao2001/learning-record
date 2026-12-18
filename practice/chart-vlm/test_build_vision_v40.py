"""CPU-only tests for v40. No model calls or new holdout access."""
from collections import Counter
from copy import deepcopy
import unittest

import build_vision_v40 as m


class VisionPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old=m.inventory()
        cls.rows=m.generate(*cls.old[:3],cls.old[5])

    def test_history(self):
        info=m.validate(self.rows,self.old)
        self.assertEqual((info["scenes"],info["images"],info["rows"]),(16,48,144))
        self.assertEqual(info["visible_history"],5)
        self.assertEqual(info["protected_overlap"],0)
        self.assertEqual(info["target_history_as_target"],0)

    def test_order_and_roles(self):
        for i in range(0,len(self.rows),9):
            block=self.rows[i:i+9]
            self.assertEqual([q["role"] for q in block],["inside","tick","diff"]*3)
            self.assertEqual([q["level"] for q in block[::3]],[0,1,2])
            self.assertEqual({q["split"] for q in block},{"diagnostic"})
            self.assertEqual(len({q["question"] for q in block}),3)
            self.assertTrue(all(q["case_id"].startswith("vision-v40-") for q in block))
            self.assertEqual(len({q["expected"] for q in block[1::3]}),1)
            a,b,c=[q["expected"] for q in block[::3]]
            self.assertTrue(a<b<c and b-a==c-b)

    def test_unambiguous_and_visible(self):
        mapping=m.s.inverse()
        for q in self.rows[::3]:
            for a in q["values"]:
                y=m.s.v38.y_at(a,m.s.TOP)
                self.assertEqual(mapping[y],a)
                self.assertTrue(m.s.PLOT[1]+7<y<m.s.PLOT[3]-7)

    def test_matched(self):
        for key in ("offset","expected"):
            bar,line=[Counter(q[key] for q in self.rows[2::3] if q["chart_type"]==k)
                      for k in ("bar","line")]
            self.assertEqual(bar,line)

    def test_no_overlap_on_new_transfer(self):
        for index in (1,2):
            old=list(self.old)
            old[index]=old[index] | {tuple(self.rows[2]["operands"])}
            with self.assertRaisesRegex(ValueError,"already used"):
                m.generate(*old[:3],old[5])

    def test_drift(self):
        changed=deepcopy(self.rows)
        changed[8]["expected"]+=1
        with self.assertRaisesRegex(ValueError,"scene drift"):
            m.validate(changed,self.old)


if __name__=="__main__":
    unittest.main()
