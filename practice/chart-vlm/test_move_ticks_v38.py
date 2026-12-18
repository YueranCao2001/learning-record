"""Synthetic movement controls only."""
import unittest

from move_ticks_v38 import OFFSETS,move
from score_move_v38 import audit


class MovementTests(unittest.TestCase):
    def fixture(self):
        q=dict(role="high",position="inside",values=[22,40,57,70,86],point=2,
               expected=57,image_sha256="source",case_id="direct",scene=1)
        probe=dict(reference="direct",expected=17,role="offset")
        return q,probe

    def test_single_target(self):
        q,r=self.fixture()
        a,b=move(q,r,5)
        self.assertEqual(a["expected"],45)
        self.assertEqual(b["expected"],5)
        self.assertEqual(b["values"],[22,40,45,70,86])
        self.assertEqual(q["values"][2],57)

    def test_prevent_reorder(self):
        q,r=self.fixture()
        q["values"][1]=48
        with self.assertRaisesRegex(ValueError,"rank drift"):
            move(q,r,5)

    def test_constant_predictions(self):
        table={i:{d:dict(expected=d,score=dict(observed=10,unit_correct=True,
                 status="correct" if d==10 else "wrong_numeric")) for d in OFFSETS} for i in range(1,17)}
        result=audit(table,"offset")
        self.assertEqual(result["correct"],[0,16,0])
        self.assertEqual(result["all_correct"],0)
        self.assertEqual(result["constant"],16)
        self.assertEqual(result["increasing"],0)
        self.assertEqual(result["tens"],48)

    def test_unit_or_error(self):
        table={i:{d:dict(expected=d,score=dict(observed=d,unit_correct=i!=5,
                 status="correct" if i!=5 else "wrong_unit")) for d in OFFSETS} for i in range(1,17)}
        result=audit(table,"offset")
        self.assertEqual(result["valid"],15)
        self.assertEqual(result["increasing"],15)
        self.assertEqual(result["exact_shift"],15)
        self.assertEqual(result["all_correct"],15)


if __name__=="__main__":
    unittest.main()
