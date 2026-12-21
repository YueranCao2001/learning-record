"""Regression tests for v62 eligibility. No new transfer panel is generated."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import transfer_optics_v62 as t


class OpticsControl(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = t.read(t.V61/"data/manifest.jsonl")

    def test_frozen_inputs(self):
        self.assertEqual(t.digest(t.INPUT_FILES),t.INPUT_SHA)
        self.assertTrue(set(t.INPUT_FILES)<=set(t.HISTORY_FILES))

    def test_exact_control(self):
        self.assertEqual(len(self.rows),192)
        t.training_sources(self.rows)
        for i in (0,1,2,3,4,5):
            with self.subTest(index=i),self.assertRaisesRegex(ValueError,"equal v61"):
                rows = self.rows[:]
                rows[i] = dict(rows[i],expected=-1)
                t.training_sources(rows)

    def test_reformatted_control_is_rejected(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root/"data"
            folder.mkdir()
            for name in ("manifest.jsonl","audit.json"):
                raw = (t.V61/"data"/name).read_bytes()
                (folder/name).write_bytes(raw+b"\n")
                with self.subTest(name=name),self.assertRaisesRegex(ValueError,"control bytes"):
                    t.add_training(None,root,None)
                (folder/name).write_bytes(raw)

    def test_transfer_veto_stops_immediately(self):
        with patch.object(t,"reload_check") as reload:
            self.assertEqual(t.verify_veto(dict(may_check_reload=False)),"transfer")
            reload.assert_not_called()

    def test_reload_error_is_not_a_model_veto(self):
        with patch.object(t,"reload_check",return_value=dict(may_check_regression=False)), \
             patch.object(t,"regression") as regression, self.assertRaisesRegex(ValueError,"reload mismatch"):
            t.verify_veto(dict(may_check_reload=True))
        regression.assert_not_called()

    def test_only_a_regression_failure_allows_continuation_after_reload(self):
        with patch.object(t,"reload_check",return_value=dict(may_check_regression=True)), \
             patch.object(t,"regression",return_value=dict(may_open_fresh=False)) as regression:
            self.assertEqual(t.verify_veto(dict(may_check_reload=True)),"regression")
            regression.return_value = dict(may_open_fresh=True)
            with self.assertRaisesRegex(ValueError,"still eligible"):
                t.verify_veto(dict(may_check_reload=True))


class OpticsHistory(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref,cls.initial = t.history_lock()
        with redirect_stdout(StringIO()):
            cls.state,cls.forbidden,cls.stops = t.previous_panels(cls.ref,cls.initial)

    def test_pinned_lineage(self):
        self.assertEqual(self.ref,self.initial)
        self.assertEqual(self.ref,t.load(t.DAY/"contrast-v48/train/contrast/train-receipt.json")["artifact_sha256"])
        with patch.object(t,"HISTORY_FILES",t.HISTORY_FILES[:-1]),self.assertRaisesRegex(ValueError,"historical"):
            t.history_lock()
        for step in ("s032","s008"):
            rec = t.load(t.V61/"train"/step/"train-receipt.json")
            self.assertIn(rec["artifact_sha256"]["adapter_model.safetensors"],self.forbidden)

    def test_v61_training_and_opened_panel_retained(self):
        proof = self.stops[t.V61.name]
        self.assertIn(proof["stage"],("transfer","regression"))
        self.assertEqual(proof["digest"],t.sha(t.V61/"scores"/(proof["stage"]+".json")))
        for key,folder in (("v61","data"),("v61_transfer","transfer/data")):
            path = t.V61/folder/("manifest.jsonl" if key=="v61" else t.MANIFEST)
            self.assertEqual(t.sha(path),self.state[-1][key])
            self.assertTrue(t.cooccurrences(t.read(path))<=self.state[0])
        names = {name for group in t.sources(t.DAY/"optics-v62").values() for name in group["labels"]}
        self.assertEqual(len(names),80)
        self.assertFalse(names & self.state[3])

    def test_no_design_after_development_veto(self):
        with patch.object(t,"verify_stage",return_value=({},None)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.forbidden,self.stops)), \
             patch.object(t.endpoints,"design") as design, TemporaryDirectory() as temp:
            trial = Path(temp)/"optics-v62"
            with self.assertRaisesRegex(ValueError,"declined"):
                t.panel(trial)
            design.assert_not_called()
            self.assertFalse(trial.exists())

    def test_wrong_veto_digest(self):
        last = self.stops[t.V61.name]
        gate = {"transfer":"may_check_reload","regression":"may_open_fresh"}[last["stage"]]
        plan = dict(previous_stop=last["stage"]+".json",previous_gate=gate,
                    previous_digest=self.stops["fractions-v60"]["digest"])
        with patch.object(t,"verify_stage",return_value=(plan,self.initial)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.forbidden,self.stops)), \
             patch.object(t.endpoints,"design") as design, self.assertRaisesRegex(ValueError,"v61 veto"):
            t.panel(t.DAY/"optics-v62")
        design.assert_not_called()


if __name__=="__main__":
    main()
