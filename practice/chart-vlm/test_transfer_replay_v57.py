"""Offline tests of the frozen v55/v56 stops and v57 training lineage."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import score_replay_v57 as trainer
import transfer_replay_v57 as t


class ReplayTransfer(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference,cls.initial = t.history_lock()
        with redirect_stdout(StringIO()):
            cls.state,cls.blocked,cls.proofs = t.previous_panels(cls.reference,cls.initial)
        cls.source = t.read(t.V50/"data/manifest.jsonl")
        cls.rows = []
        for i in range(0,128,4):
            a,b = trainer.image(cls.source[i]),trainer.image(cls.source[i+2])
            cls.rows.extend((a,b,trainer.named(a,0),trainer.named(b,1)))

    def test_locks_all_legacy_inputs(self):
        self.assertEqual(len(t.HISTORY_FILES),611)
        self.assertEqual(self.reference,self.initial)
        self.assertEqual(self.reference,t.load(t.DAY/"contrast-v48/train/contrast/train-receipt.json")["artifact_sha256"])
        with patch.object(t,"HISTORY_FILES",t.HISTORY_FILES[:-1]),self.assertRaisesRegex(ValueError,"historical"):
            t.history_lock()

    def test_dual_development_veto(self):
        for trial in ("bind-v55","joint-v56"):
            path = t.DAY/trial/"scores/dev.json"
            self.assertFalse(t.load(path)["may_check_transfer"])
            self.assertEqual(self.proofs[trial],dict(stage="dev",digest=t.sha(path)))
            for step in ("s016","s064"):
                receipt = t.load(t.DAY/trial/"train"/step/"train-receipt.json")
                self.assertIn(receipt["artifact_sha256"]["adapter_model.safetensors"], self.blocked)

    def test_no_fictitious_panels(self):
        self.assertEqual(tuple(map(len,self.state[:4])),(16430,4187,5978,1833))
        self.assertEqual(list(self.state[-1])[-4:],["v54","v54_transfer","v55","v56"])
        self.assertTrue(t.cooccurrences(t.read(t.V54/"transfer/data"/t.MANIFEST)) <= self.state[0])

    def test_sources_are_mid_v50(self):
        t.training_sources(self.rows)
        self.assertEqual(set(self.rows[0]["labels"]),{"书包","帆布包","腰包","挎包","登山包"})
        self.assertEqual([q["task"] for q in self.rows[:4]],["difference","difference","read","read"])

    def test_truncated_manifest(self):
        with self.assertRaisesRegex(ValueError,"missing"):
            t.training_sources(self.rows[:-4])

    def test_new_labels_or_wrong_image(self):
        for field, value in (("labels",self.rows[0]["labels"][::-1]), ("image_sha256","f"*64),
                             ("source_case",self.source[-1]["case_id"]), ("values",[1,2,3,4,5]),
                             ("image_path","test.png"),("split","holdout")):
            with self.subTest(key=field),self.assertRaisesRegex(ValueError,"unregistered"):
                t.training_sources([dict(self.rows[0],**{field:value}),*self.rows[1:]])

    def test_modalities_are_balanced_per_update(self):
        rows = deepcopy(self.rows)
        rows[0],rows[6] = rows[6],rows[0]
        with self.assertRaisesRegex(ValueError,"modalities"):
            t.training_sources(rows)

    def test_transfer_labels_are_new(self):
        names = {x for v in t.sources(t.DAY/"replay-v57").values() for x in v["labels"]}
        self.assertEqual(len(names),80)
        self.assertFalse(names & self.state[3])

    def test_previous_directory_rejected(self):
        with self.assertRaisesRegex(ValueError,"unregistered"):
            t.inventory(t.DAY/"joint-v56")

    def test_cannot_open_a_rejected_candidate(self):
        with patch.object(t,"verify_stage",return_value=({},None)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.blocked,self.proofs)), \
             patch.object(t,"design") as design, TemporaryDirectory() as temp:
            trial = Path(temp)/"replay-v57"
            with self.assertRaisesRegex(ValueError,"declined"):
                t.panel(trial)
            design.assert_not_called()
            self.assertFalse(trial.exists())

    def test_wrong_previous_evidence(self):
        plan = dict(previous_stop="dev.json",previous_digest=self.proofs["bind-v55"]["digest"])
        with patch.object(t,"verify_stage",return_value=(plan,self.reference)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.blocked,self.proofs)), \
             patch.object(t,"design") as design, self.assertRaisesRegex(ValueError,"v56 veto"):
            t.panel(t.DAY/"replay-v57")
        design.assert_not_called()

    def test_geometry_at_archived_heights(self):
        # Replay on v54 numeric values, never open a v57 panel from a unit test.
        old = t.read(t.V54/"transfer/data"/t.MANIFEST)
        groups = t.sources(t.DAY/"replay-v57")
        rows = [t.old.substitute(ref,q["values"],q["top_tick"]//q["tick_step"],groups,"v57")
                for ref,q in zip(t.read(t.TEMPLATES),old,strict=True)]
        layout,ticks = t.geometry(rows,groups)
        self.assertEqual([q["expected"] for q in rows],[q["expected"] for q in old])
        self.assertEqual({v["min_spacing"] for v in ticks.values()},{14})
        self.assertGreater(min(c["min_axis_data_gap"] for c in layout["charts"].values()),0)


if __name__=="__main__":
    main()
