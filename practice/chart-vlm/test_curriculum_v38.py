"""No CUDA or external models required."""
from copy import deepcopy
import unittest

import curriculum_v38 as c
from train_ticks_v38 import schedule


class CurriculumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = c.design()

    def test_paired_roles(self):
        for a,b in zip(self.data["repeat"],self.data["ticks"],strict=True):
            self.assertEqual(a["source"],b["source"])
            self.assertEqual(a["point"],b["point"])
            if b["role"] in ("direct","gap"):
                self.assertEqual(a,b)
            else:
                self.assertNotEqual(a["question"],b["question"])

    def test_reconstruct(self):
        for _,(direct,lower,offset,gap) in schedule(self.data["ticks"],{"steps":96}):
            self.assertEqual(lower["expected"]%direct["tick_step"],0)
            self.assertTrue(0<offset["expected"]<direct["tick_step"])
            self.assertEqual(direct["expected"],lower["expected"]+offset["expected"])
            self.assertEqual(gap["expected"],gap["operands"][0]-gap["operands"][1])
            self.assertIn(direct["expected"],gap["operands"])

    def test_repetitions(self):
        for _,(a,b,c,d) in schedule(self.data["repeat"],{"steps":96}):
            self.assertEqual(len({(x["question"],x["expected"]) for x in (a,b,c)}),1)
            self.assertEqual(d["task"],"difference")

    def test_per_image(self):
        q = self.data["ticks"][::4]
        self.assertEqual(len({r["image_sha256"] for r in q}),48)
        self.assertEqual(len({(r["image_sha256"],r["point"]) for r in q}),96)
        self.assertTrue(all(r["unit"] and not r["value_labels"] and r["split"]=="train" for r in q))

    def test_bad_block(self):
        rows = deepcopy(self.data["ticks"])
        rows[2]["image_sha256"]="changed"
        with self.assertRaisesRegex(ValueError,"unmatched"):
            list(schedule(rows,{"steps":96}))

    def test_holdout_forbidden(self):
        q = dict(self.data["ticks"][0],split="holdout")
        with self.assertRaisesRegex(ValueError,"source"):
            list(c.examples(q,1,0,1,[],"ticks"))


if __name__=="__main__":
    unittest.main()
