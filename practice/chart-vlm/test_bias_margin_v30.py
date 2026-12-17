import unittest
from bias_margin_v30 import frequencies, panel, regime


def item(gold,value,unit=True):
    return dict(expected=gold,tick_step=10,outputs=dict(margin=dict(formatted=dict(
        observed=value,unit_correct=unit,status="correct" if unit and value==gold else "wrong_numeric"))))


class TickCountingTest(unittest.TestCase):
    def test_counts_and_correctness(self):
        out = frequencies([item(20,20),item(24,10),item(10,10),item(4,0),item(3,10,False),item(7,None)])
        self.assertEqual((out["n"],out["gold_multiple"],out["one_tick_reference"]),(6,2,1))
        self.assertEqual(out["models"]["margin"],dict(multiple=3,one_tick=2,correct=2,
                         off_grid_to_multiple=1,zero=1,invalid=2))

    def test_categories_and_empty_bins(self):
        self.assertEqual([regime(v,20) for v in (19,20,21)],["sub","one","multi"])
        self.assertEqual(panel([item(10,10)]*48)["by_step"]["20"]["all"]["n"],0)
        with self.assertRaisesRegex(ValueError,"48 differences"):
            panel([item(10,10)])


if __name__=="__main__":
    unittest.main()
