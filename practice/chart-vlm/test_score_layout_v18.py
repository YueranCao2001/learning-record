import unittest

from score_layout_v18 import ARMS, POSITIONS, summarize


def cases():
    rows = []
    for scene in range(1,17):
        for offset in (0,1,5):
            expected = 50+offset if scene%2 else 50-offset
            obs = dict(status="correct",unit_correct=True,observed=expected)
            rows.append(dict(scene=scene,offset=offset,source_id=f"{scene}/{offset}",
                             moving="high" if scene%2 else "low",expected=expected,
                             answers={a:{k:obs.copy() for k in POSITIONS} for a in ARMS}))
    return rows


class LayoutTests(unittest.TestCase):
    def test_equal_errors(self):
        rows = cases()
        for q in rows[:3]:
            for out in q["answers"]["point"].values():
                out.update(status="wrong_numeric",observed=out["observed"]-2)
        r = summarize(rows)["point"]
        self.assertEqual(len(r["all_equal"]),48)
        self.assertEqual(len(r["all_wrong_unchanged"]),3)
        self.assertEqual(len(r["all_correct"]),45)
        self.assertEqual(len(r["step1_all_exact"]),15)
        self.assertEqual(len(r["right"]["step5"]["delta"]),16)

    def test_single_layout_flip(self):
        rows = cases()
        rows[4]["answers"]["point"]["down"].update(status="wrong_numeric",observed=50)
        rows[6]["answers"]["point"]["right"].update(status="wrong_unit",unit_correct=False)
        r = summarize(rows)["point"]
        self.assertEqual(r["down"]["changes"]["lost"],1)
        self.assertEqual(r["down"]["changed_numeric"],["2/1"])
        self.assertEqual(r["right"]["changed_numeric"],[])
        self.assertEqual(len(r["step5_all_exact"]),15)
        self.assertEqual(len(r["step1_all_exact"]),14)
        self.assertEqual(r["right"]["usable"],47)

    def test_wrong_grid(self):
        data = cases()
        with self.assertRaises(ValueError):
            summarize(data[:-1])
        data[1]["expected"] = 53
        with self.assertRaises(ValueError):
            summarize(data)


if __name__=="__main__":
    unittest.main()
