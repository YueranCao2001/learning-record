"""Run without GPU against committed sources, including when v64 has no regression run."""
import unittest
from unittest.mock import patch

import midpoint_audit_v64 as audit


class MidpointAudit(unittest.TestCase):
    def test_gap_and_point_are_different(self):
        self.assertTrue(audit.midpoint(dict(tick_step=10,values=[15,25,35,45,55])))
        self.assertFalse(audit.midpoint(dict(tick_step=10,values=[15,20,35,45,55])))
        self.assertFalse(audit.midpoint(dict(tick_step=10,values=[10,20,30,40,50])))

    def test_frozen_training(self):
        info = audit.training()
        self.assertEqual(info["available_images"],24)
        self.assertEqual(info["roles"],dict(near=4,far=4))
        self.assertEqual(list(info["coverage"].values()),[0,0,0,0,8])
        self.assertEqual(set(info["overlap"]),{"dev","v3","v4","v5"})
        for counts in info["overlap"].values():
            self.assertEqual(counts,dict(image_sha256=0,source_group=0,values=0))

    def test_no_retrospective_rematching(self):
        before,after = map(audit.unmarked,(audit.PREV,audit.CURRENT))
        after[0] = dict(after[0],expected=after[0]["expected"]+1)
        with patch.object(audit,"unmarked",side_effect=[before,after]):
            with self.assertRaisesRegex(ValueError,"unmatched gap"):
                audit.training()

    def test_v5_regression(self):
        info = audit.summary(audit.PREV,"v5")
        mid = info["difference_mid"]
        self.assertEqual((mid["n"],mid["base"],mid["candidate"]),(4,4,2))
        self.assertEqual(mid["lost"],["v5-holdout-01-a","v5-holdout-07-a"])
        self.assertEqual(info["read_mid"]["lost"],["v5-holdout-11-b"])
        self.assertEqual(info["difference_other"]["candidate"],1)

    def test_duplicate_answer(self):
        questions = audit.rows(audit.KNOWN["v5"])
        answers = audit.rows(audit.PREV/"scores/v5.jsonl")
        answers[4] = answers[0]
        with patch.object(audit,"rows",side_effect=[questions,answers]):
            with self.assertRaisesRegex(ValueError,"incomplete panel"):
                audit.summary(audit.PREV,"v5")


if __name__ == "__main__":
    unittest.main()
