"""Replay known vetoes and use only historical charts for the v58 transfer tests."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import transfer_unit_v58 as t


class UnitTransfer(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference,cls.initial = t.history_lock()
        with redirect_stdout(StringIO()):
            cls.state,cls.blocked,cls.proofs = t.previous_panels(cls.reference,cls.initial)
        # A small historical fixture; the trainer separately verifies exact row selection.
        examples = t.read(t.V49/"data/manifest.jsonl")
        grouped = {}
        for q in examples:
            grouped.setdefault(q["image_sha256"],{}).setdefault(q["task"],q)
        cls.rows = [dict(q,modality="image",source_case=q["case_id"])
                    for tasks in list(grouped.values())[:16] for q in (tasks["highest"],tasks["read"])]

    def test_inherited_history(self):
        self.assertEqual(len(t.HISTORY_FILES),669)
        with patch.object(t,"HISTORY_FILES",t.HISTORY_FILES[:-1]),self.assertRaisesRegex(ValueError,"historical"):
            t.history_lock()

    def test_comparison_is_not_initialization(self):
        self.assertNotEqual(self.reference,self.initial)
        self.assertEqual(self.reference,t.load(t.DAY/"contrast-v48/train/contrast/train-receipt.json")["artifact_sha256"])
        self.assertEqual(self.initial,t.load(t.V57/"train/s032/train-receipt.json")["artifact_sha256"])
        for adapter in (self.reference,self.initial):
            self.assertIn(adapter["adapter_model.safetensors"],self.blocked)

    def test_v57_veto_is_retained(self):
        self.assertEqual(self.proofs["replay-v57"],{"stage":"regression","digest":t.sha(t.V57/"scores/regression.json")})
        verdict = t.load(t.V57/"scores/v3.json")
        high = verdict["metrics"]["candidate"]["formatted"]["highest"]
        self.assertEqual((high["answer_correct"],high["strict_correct"]),(16,12))
        self.assertGreater(verdict["metrics"]["base"]["formatted"]["highest"]["strict_correct"],high["strict_correct"])

    def test_v57_distractors_are_blocked(self):
        rows = t.read(t.V57/"transfer/data"/t.MANIFEST)
        self.assertEqual(tuple(map(len,self.state[:4])),(16566,4203,6010,1913))
        self.assertEqual(list(self.state[-1])[-2:],["v57","v57_transfer"])
        self.assertTrue(t.cooccurrences(rows)<=self.state[0])
        self.assertTrue({q["image_sha256"] for q in rows}<=self.state[2])
        with self.assertRaisesRegex(ValueError,"repeated"):
            t.add_panel(deepcopy(self.state),t.V57)

    def test_matches_v49(self):
        t.training_sources(self.rows)

    def test_category_unit_or_answer_tampered(self):
        for key, value in (("unit","人"),("expected","错"),("modality","text"),
                           ("source_case","v3-holdout-01-a"),("question","changed"),
                           ("image_sha256","0"*64),("labels",self.rows[0]["labels"][::-1])):
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,"unregistered"):
                t.training_sources([dict(self.rows[0],**{key:value}),*self.rows[1:]])

    def test_missing_question(self):
        with self.assertRaisesRegex(ValueError,"missing"):
            t.training_sources(self.rows[:-1])

    def test_mixed_images(self):
        rows = self.rows[:]
        rows[1],rows[3] = rows[3],rows[1]
        with self.assertRaisesRegex(ValueError,"unpaired"):
            t.training_sources(rows)

    def test_labels_are_new(self):
        names = {name for g in t.sources(t.DAY/"unit-v58").values() for name in g["labels"]}
        self.assertEqual(len(names),80)
        self.assertFalse(names & self.state[3])

    def test_cannot_open_on_development_veto(self):
        with patch.object(t,"verify_stage",return_value=({},None)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.blocked,self.proofs)), \
             patch.object(t,"design") as design, TemporaryDirectory() as temp:
            trial = Path(temp)/"unit-v58"
            with self.assertRaisesRegex(ValueError,"declined"):
                t.panel(trial)
            design.assert_not_called()
            self.assertFalse(trial.exists())

    def test_wrong_previous_verdict(self):
        plan = dict(previous_stop="regression.json",previous_gate="may_open_fresh",
                    previous_digest=self.proofs["final-v54"]["digest"])
        with patch.object(t,"verify_stage",return_value=(plan,self.initial)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.blocked,self.proofs)), \
             patch.object(t,"design") as design, self.assertRaisesRegex(ValueError,"v57 veto"):
            t.panel(t.DAY/"unit-v58")
        design.assert_not_called()

    def test_geometry_at_archived_positions(self):
        # No v58 question generation. Check label boxes against previously consumed v57 charts.
        old = t.read(t.V57/"transfer/data"/t.MANIFEST)
        groups = t.sources(t.DAY/"unit-v58")
        rows = [t.old.substitute(ref,q["values"],q["top_tick"]//q["tick_step"],groups,"v58")
                for ref,q in zip(t.read(t.TEMPLATES),old,strict=True)]
        layout,ticks = t.geometry(rows,groups)
        self.assertEqual([q["expected"] for q in rows],[q["expected"] for q in old])
        self.assertEqual({v["min_spacing"] for v in ticks.values()},{14})
        self.assertGreater(min(c["min_axis_data_gap"] for c in layout["charts"].values()),0)


if __name__=="__main__":
    main()
