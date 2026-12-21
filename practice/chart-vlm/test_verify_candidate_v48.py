"""Unit fixtures for fail-closed reporting. Not an evaluation of the model."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import verify_candidate_v48 as progress


class ReleaseProgress(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        (self.root/"scores").mkdir()
        self.dev=dict(candidate="contrast",checkpoint="s016",may_check_transfer=True,
                      adapters={"contrast":{"fixture":"value"}})
        self.transfer=dict(adapter={"fixture":"value"},metrics={},transfer_checks=dict(axis=True,labels=True,probes=True),
                           may_check_reload=True)
        self.patches=patch.multiple(progress,development=lambda *_:self.dev,panel=lambda _:None,
                                    score=lambda *_:self.transfer,
                                    reload_check=lambda *_:dict(may_check_regression=True),
                                    regression=lambda *_:dict(regression=dict(v3=True,v4=True,v5=False),
                                                              may_open_fresh=False))
        self.patches.start()
        self.addCleanup(self.patches.stop)

    def add(self,*names):
        for name in names:
            (self.root/"scores"/(name+".json")).write_text("{}",encoding="utf8")

    def test_pending(self):
        result=progress.verify(self.root)
        self.assertEqual((result["stop"],result["reason"]),("dev","pending"))
        self.assertFalse(result["local_pass"])

    def test_incomplete_not_a_pass(self):
        self.add("dev")
        report=progress.verify(self.root)
        self.assertEqual(report["stop"],"transfer")
        self.assertFalse(report["local_pass"])

    def test_external_weight_path_does_not_change_progress_root(self):
        self.add("dev")
        dest=self.root/"separate"
        with patch.object(progress,"sha",return_value="value") as digest, \
             patch.object(progress,"saved_hashes",return_value={"valid":True}), \
             patch("score_contrast_v48.load",return_value={"factors_after":{"valid":True}}) as load:
            record=progress.verify(self.root,weights_root=dest)
        self.assertTrue(record["local_weights_verified"])
        self.assertFalse(record["local_pass"])
        digest.assert_called_with(dest/"train/contrast/adapter/fixture")
        load.assert_called_with(self.root/"train/contrast/train-receipt.json")

    def test_missing_predecessor_rejected(self):
        self.add("dev","reload")
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            progress.verify(self.root)

    def test_cannot_ignore_veto(self):
        self.add("dev","transfer")
        self.transfer["transfer_checks"]["probes"]=False
        self.transfer["may_check_reload"]=False
        self.assertEqual(progress.verify(self.root)["reason"],"failed")
        self.add("reload")
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            progress.verify(self.root)

    def test_adapter_changed(self):
        self.add("dev","transfer")
        self.transfer["adapter"]={"fixture":"other"}
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            progress.verify(self.root)

    def test_history_stops_before_independent(self):
        self.add("dev","transfer","reload","regression")
        report=progress.verify(self.root)
        self.assertEqual((report["stop"],report["reason"]),("regression","failed"))
        self.assertFalse(report["local_pass"])


if __name__=="__main__":
    unittest.main()
