"""Training-source, trajectory and selection safeguards; no GPU required."""
import copy
from collections import Counter
import unittest

from build_ruler_v35 import SOURCE, design
from train_ruler_v35 import STOPS, PLAN, load, schedule
from transfer_layout_v19 import read
from score_response_v4 import eligibility


class RulerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = design()
        cls.plan = load(PLAN)

    def test_training_images_only(self):
        src = {q["case_id"]:q for q in read(SOURCE)}
        self.assertEqual(len(self.rows), 144)
        self.assertEqual(len({(q["image_sha256"],q["question"]) for q in self.rows}),144)
        self.assertEqual(len({q["image_sha256"] for q in self.rows}),72)
        for q in self.rows:
            self.assertEqual(q["split"],"train")
            for key in ("source_group","template_family","values","value_labels","image_sha256","image_path"):
                self.assertEqual(q[key], src[q["origin"]][key])

    def test_contrast(self):
        counts = Counter()
        for i in range(0,144,6):
            near,far,point,fine,other,labelled = self.rows[i:i+6]
            for r in (far,point):
                self.assertEqual(near["image_sha256"],r["image_sha256"])
            for r in (near,far,fine,labelled):
                a,b = r["operands"]
                self.assertTrue({a,b}.issubset(r["values"]))
                self.assertEqual(a-b,r["expected"])
            self.assertIn(point["expected"],point["values"])
            self.assertEqual(near["expected"],near["tick_step"])
            counts[far["expected"]//far["tick_step"]] += 1
            self.assertEqual(fine["image_sha256"],other["image_sha256"])
        self.assertEqual(counts,{2:8,3:8,4:8})

    def test_schedule(self):
        batches = list(schedule(self.rows,self.plan))
        self.assertEqual(batches,list(schedule(self.rows,self.plan)))
        self.assertEqual(len(batches),144)
        self.assertEqual(set(STOPS.values()),{12,36,72,144})
        for epoch in (1,2):
            ids = [q["case_id"] for e,pair in batches if epoch==e for q in pair]
            self.assertEqual(sorted(ids),sorted(q["case_id"] for q in self.rows))

    def test_corrupt_block(self):
        broken = copy.deepcopy(self.rows)
        broken[0]["role"] = "fine"
        with self.assertRaisesRegex(ValueError,"roles"):
            list(schedule(broken,self.plan))

    def test_cannot_bypass_protection(self):
        rank = dict(dev_ranking=list(STOPS), checks={k:dict(eligible=True) for k in STOPS})
        scores = {k:dict(schema=24,highest=4) for k in ["base",*STOPS]}
        self.assertEqual(eligibility(rank,scores),"s012")
        scores["s012"]["highest"] = 3
        scores["s036"]["schema"] = 22
        rank["checks"]["s072"]["eligible"] = False
        self.assertEqual(eligibility(rank,scores),"s144")
        scores["s144"]["schema"] = 21
        self.assertIsNone(eligibility(rank,scores))


if __name__=="__main__":
    unittest.main()
