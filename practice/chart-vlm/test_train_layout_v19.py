import unittest
from random import Random

from train_layout_v19 import ARMS, SEED, compare, design, pool


def example():
    rows = {a:design(pool(), a) for a in ARMS}
    order = list(range(128))
    Random(SEED).shuffle(order)
    records = {}
    for arm in ARMS:
        for q in rows[arm]:
            if q["layout"] == "down":
                q["image_sha256"] = "test-"+q["image_sha256"]
        records[arm] = dict(step_logs=[dict(case_id=rows[arm][i]["case_id"], step=j,
                                           supervised_tokens=18) for j,i in enumerate(order,1)])
    return records, rows


class MatchedTests(unittest.TestCase):
    def test_design(self):
        records, rows = example()
        compare(records, rows)
        self.assertEqual(sum(q["layout"]=="down" for q in rows["shift"]),64)
        self.assertEqual(len(set(q["source_id"] for q in rows["shift"])),64)
        self.assertTrue(all(q["layout"]=="original" for q in rows["repeat"]))

    def test_wrong_target(self):
        records, rows = example()
        rows["shift"][0]["expected"] = -20
        with self.assertRaises(ValueError):
            compare(records, rows)

    def test_shift_first(self):
        records, rows = example()
        for arm in ARMS:
            records[arm]["step_logs"].reverse()
        with self.assertRaises(ValueError):
            compare(records, rows)

    def test_token_budget(self):
        records, rows = example()
        records["shift"]["step_logs"][9]["supervised_tokens"] += 1
        with self.assertRaises(ValueError):
            compare(records, rows)


if __name__ == "__main__":
    unittest.main()
