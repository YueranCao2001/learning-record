"""Regression tests for training order and the release stop, with no generation."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import score_mid_v50 as mid
import verify_candidate_v49 as status


class Order(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.rows, cls.ref=mid.inputs(status.DAY/"mid-v50")

    def test_every_block_has_controls(self):
        stream=mid.schedule(self.rows,self.plan["seed"])
        self.assertEqual(len({q["case_id"] for q in stream}),264)
        old={q["case_id"] for q in self.rows[:200]}
        for start in range(0,264,66):
            chunk=stream[start:start+66]
            self.assertEqual(sum(q["case_id"] in old for q in chunk),50)
        self.assertEqual([q["case_id"] for q in stream if q["case_id"] in old],
                         [q["case_id"] for q in self.ref["step_logs"]])

    def test_reject_other_split_and_wrong_order(self):
        data=self.rows.copy()
        data[-1]=dict(data[-1],split="dev")
        with self.assertRaises(ValueError):
            mid.schedule(data,608)
        with self.assertRaises(ValueError):
            mid.schedule(self.rows,607)

    def test_no_old_adapter_substitution(self):
        self.assertNotEqual(self.plan["initial"],self.plan["parent"])
        self.assertEqual(self.plan["initial"],self.ref["parent"])


class Progress(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)/"mid-v50"
        (self.root/"scores").mkdir(parents=True)
        (self.root/"scores/checkpoints.json").write_bytes(b'{"original":{"checks":{}},"selected":"s198"}')

    def test_pending(self):
        self.assertFalse(status.verify(self.root)["local_pass"])

    def test_out_of_order(self):
        (self.root/"scores/regression.json").touch()
        with self.assertRaises(ValueError):
            status.verify(self.root)

    def test_failed_screen_never_calls_transfer(self):
        (self.root/"scores/dev.json").touch()
        with patch.object(mid,"development",return_value={"candidate":None,"may_check_transfer":False}):
            self.assertEqual(status.verify(self.root)["stop"],"dev")
            (self.root/"scores/transfer.json").touch()
            with self.assertRaises(ValueError):
                status.verify(self.root)

    def test_swapped_checkpoint(self):
        (self.root/"scores/dev.json").touch()
        dev=dict(candidate="mid",may_check_transfer=True,checkpoint="s066")
        with patch.object(mid,"development",return_value=dev):
            with self.assertRaises(ValueError):
                status.verify(self.root)


if __name__=="__main__":
    unittest.main()
