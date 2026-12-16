"""Synthetic tests for the paired 2x2 label intervention and its cross-checks."""
from copy import deepcopy
import unittest

from partial_views_v16 import ARMS,VIEWS,layout_of,summarize


def dataset(patterns):
    return [dict(scene=i+1,outputs={arm:{key:dict(status="correct" if value=="1" else "wrong_numeric")
                     for key,value in zip(VIEWS,patterns[i%len(patterns)],strict=True)} for arm in ARMS})
            for i in range(24)]


class PartialTest(unittest.TestCase):
    def test_complement_and_identity(self):
        simple = [dict(role="diff",scene=i+1,value_labels=False,indices=[4,1],values=[9,5,7,1,16],
                       image_path="view.png",image_sha256="base",case_id="x",expected=11,question="q")
                  for i in range(24) for _ in range(6)]
        out = layout_of(simple)
        self.assertEqual(len(out),48)
        self.assertEqual([q["labelled_indices"] for q in out[:2]],[[1,4],[0,2,3]])
        self.assertTrue(all(q["question"]=="q" and q["expected"]==11 for q in out))
        simple[6]["indices"] = [2,2]
        with self.assertRaisesRegex(ValueError,"base scene"):
            layout_of(simple)

    def test_label_removal_and_order(self):
        result = summarize(dataset(["0101","1010"]))["switch"]
        self.assertEqual(set(result["correct"].values()),{12})
        edge = result["changes"]["axis_to_targets"]
        self.assertEqual((edge["gained"],edge["lost"],edge["net"]),(12,12,0))
        self.assertEqual(edge["gained_ids"],list(range(1,25,2)))
        self.assertEqual(result["interaction"],0)

    def test_interaction_direction(self):
        rows = dataset(["0001"])
        self.assertEqual(summarize(rows)["fixed"]["interaction"],24)
        self.assertEqual(summarize(dataset(["0100"]))["switch"]["interaction"],-24)
        rows[0] = deepcopy(rows[1])
        with self.assertRaisesRegex(ValueError,"scene"):
            summarize(rows)


if __name__=="__main__":
    unittest.main()
