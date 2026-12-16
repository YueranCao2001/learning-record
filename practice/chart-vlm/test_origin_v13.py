"""Exercise the registered preconditions without loading a model."""
from copy import deepcopy
import unittest
from unittest.mock import patch
from pathlib import Path

from blend_origin_v13 import sources
from score_origin_v13 import PLAN, PIN, interpretation, sha
from train_origin_v13 import inputs, match


class OriginControls(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(sha(PLAN),PIN)
        original,other = inputs()
        self.assertNotEqual(original["artifact_sha256"],other["parent"])
        self.assertEqual(other["supervised_tokens"],571)

    def test_schedule_and_source(self):
        original,other = inputs()
        with self.assertRaisesRegex(ValueError,"starting state"):
            match(other,original,other)
        candidate = deepcopy(other)
        candidate.update(parent=original["artifact_sha256"],
                         parameter_sha256_before=original["parameter_sha256_after"])
        match(candidate,original,other)
        candidate["step_logs"][0]["supervised_tokens"] += 1
        with self.assertRaisesRegex(ValueError,"order or mask"):
            match(candidate,original,other)

    def test_fewer_frequent_errors_does_not_imply_gain(self):
        result = dict(gained=1,lost=2,net=-1,
                      errors={"both":{"in_top_five":8},"restart":{"in_top_five":4}})
        self.assertFalse(interpretation(result,False)["useful"])
        self.assertTrue(interpretation(result,False)["may_blend"])
        self.assertFalse(interpretation(result,True)["may_blend"])
        result.update(lost=0,net=1)
        self.assertFalse(interpretation(result,False)["may_blend"])
        self.assertTrue(interpretation(result,False)["useful"])

    def test_no_complement_disables_blend(self):
        with patch("blend_origin_v13.development",return_value={"may_check_transfer":False}), \
                patch("score_origin_v13.seen",return_value={"may_blend":False}):
            with self.assertRaisesRegex(ValueError,"no complementary"):
                sources(Path("unused"))


if __name__=="__main__":
    unittest.main()
