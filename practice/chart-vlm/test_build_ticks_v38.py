"""Synthetic and source-free contract checks for the v38 mixed-position panel."""
import unittest
from unittest.mock import patch

import build_ticks_v38 as ticks


def synthetic_catalog():
    groups = {s[0] for s in ticks.SPECS}
    lines = {"v3-journey", "v3-shift", "v3-tasting"}
    return {group: ("line" if group in lines else "bar", "个", list("甲乙丙丁戊"))
            for group in groups}


class TickTests(unittest.TestCase):
    def setUp(self):
        mocked = patch.object(ticks.original, "catalog", return_value=synthetic_catalog())
        mocked.start()
        self.addCleanup(mocked.stop)
        self.rows = [q for n,spec in enumerate(ticks.SPECS,1) for q in ticks.make_scene(n,*spec)]

    def test_scene_order_and_arithmetic(self):
        ticks.validate(self.rows,set(),set(),set(),set())
        for n in range(0,48,3):
            high,low,diff = self.rows[n:n+3]
            self.assertEqual([high["role"], low["role"], diff["role"]],["high","low","diff"])
            self.assertEqual({high["position"],low["position"]},{"tick","inside"})
            self.assertEqual(high["expected"]-low["expected"],diff["expected"])
            self.assertEqual([high["point"],low["point"]],diff["indices"])
            self.assertEqual([high["read_label"],low["read_label"]],diff["operand_labels"])
            self.assertTrue(all(q["top_tick"]==240 and q["tick_step"]==20
                                and not q["value_labels"] for q in (high,low,diff)))

    def test_clip_and_tick_guards(self):
        for values in ((80,79,74,228,231),(71,60,30,40,50),(80,60,31,45,53)):
            with self.assertRaises(ValueError):
                ticks.make_scene(1,"v3-shift",0,1,values)

    def test_pixel_inverse_and_collision(self):
        mapping = ticks.inverse()
        self.assertEqual(len(mapping),241)
        for x in range(241):
            self.assertEqual(mapping[ticks.y_at(x,240)],x)
        with patch.object(ticks,"y_at",return_value=120), self.assertRaisesRegex(ValueError,"collision"):
            ticks.inverse()

    def test_reject_historical_distractor_pair(self):
        diff = self.rows[2]
        others = [value for i,value in enumerate(diff["values"]) if i not in diff["indices"]]
        pair = tuple(sorted(others[:2],reverse=True))
        with self.assertRaisesRegex(ValueError,"numeric pair"):
            ticks.validate(self.rows,{pair},set(),set(),set())

    def test_reject_previously_exposed_point(self):
        q = self.rows[0]
        slot = (q["source_group"],q["point"],q["expected"])
        with self.assertRaisesRegex(ValueError,"labelled point"):
            ticks.validate(self.rows,set(),{slot},set(),set())
        with self.assertRaisesRegex(ValueError,"past read"):
            ticks.validate(self.rows,set(),set(),{(q["read_label"],q["expected"])},set())

    def test_reject_tampered_answer_and_holdout_prompt(self):
        with self.assertRaisesRegex(ValueError,"v5 prompt overlap"):
            ticks.validate(self.rows,set(),set(),set(),{self.rows[0]["question"]})
        self.rows[2]["expected"] += 1
        with self.assertRaisesRegex(ValueError,"scene, prompt or order"):
            ticks.validate(self.rows,set(),set(),set(),set())


if __name__=="__main__":
    unittest.main()
