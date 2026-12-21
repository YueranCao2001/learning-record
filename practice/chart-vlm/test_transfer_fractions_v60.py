"""Only archived inputs are used for these v60 transfer guards."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import transfer_fractions_v60 as t


class FractionsTransfer(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference,cls.initial = t.history_lock()
        with redirect_stdout(StringIO()):
            cls.state,cls.blocked,cls.proofs = t.previous_panels(cls.reference,cls.initial)
        # Exercise provenance independently of the trainer's exact question selection.
        cls.rows = t.read(t.V59/"data/manifest.jsonl")
        halves = t.read(t.V32/"data/manifest.jsonl")[:24]
        mid = t.read(t.DAY/"mid-v50/data/manifest.jsonl")[200:208]
        cls.rows[2::4] = [dict(q,modality="image",source_trial=trial,source_case=q["case_id"])
                          for trial,qs in (("half-v32",halves),("mid-v50",mid)) for q in qs]

    def test_historical_lock(self):
        self.assertEqual(len(t.HISTORY_FILES),723)
        with patch.object(t,"HISTORY_FILES",t.HISTORY_FILES[:-1]),self.assertRaisesRegex(ValueError,"historical"):
            t.history_lock()

    def test_restart_from_v48_only(self):
        self.assertEqual(self.reference,self.initial)
        self.assertEqual(self.reference,t.load(t.DAY/"contrast-v48/train/contrast/train-receipt.json")["artifact_sha256"])
        previous = t.load(t.V59/"train/s032/train-receipt.json")["artifact_sha256"]
        self.assertNotEqual(self.initial,previous)
        self.assertIn(previous["adapter_model.safetensors"],self.blocked)
        with self.assertRaisesRegex(ValueError,"restart"):
            t.previous_panels(self.reference,previous)

    def test_v59_veto_is_retained(self):
        self.assertEqual(self.proofs["balance-v59"],{"stage":"transfer","digest":t.sha(t.V59/"scores/transfer.json")})
        report = t.load(t.V59/"scores/transfer.json")
        self.assertEqual(report["transfer_checks"],{"axis":False,"labels":True,"probes":True})
        self.assertEqual(report["metrics"]["axis"]["formatted"]["correct"],{"base":4,"balance":1})
        with self.assertRaisesRegex(ValueError,"transfer failed"):
            t.reload_check(t.V59,report,True)

    def test_inventory_includes_all_half_step_images(self):
        rows = t.read(t.V32/"data/manifest.jsonl")
        self.assertEqual(len(rows),48)
        self.assertTrue(t.cooccurrences(rows)<=self.state[0])
        self.assertTrue({tuple(q["values"]) for q in rows}<=self.state[1])
        self.assertTrue({q["image_sha256"] for q in rows}<=self.state[2])

    def test_inventory_includes_distractors(self):
        rows = t.read(t.V59/"transfer/data"/t.MANIFEST)
        self.assertEqual(tuple(map(len,self.state[:4])),(16846,4235,6074,2073))
        self.assertEqual(list(self.state[-1])[-2:],["v59","v59_transfer"])
        self.assertTrue(t.cooccurrences(rows)<=self.state[0])
        self.assertTrue({q["image_sha256"] for q in rows}<=self.state[2])
        with self.assertRaisesRegex(ValueError,"repeated"):
            t.add_panel(deepcopy(self.state),t.V59)

    def test_exact_historical_training_sources(self):
        t.training_sources(self.rows)

    def test_three_ticks_with_equal_offsets(self):
        rows = self.rows[:]
        pool = t.read(t.DAY/"mid-v50/data/manifest.jsonl")[200:]
        for i,kind in enumerate(("bar","line")):
            q = next(q for q in pool if q["position"]=="equal_offset" and q["chart_type"]==kind
                     and q["tick_step"]==20 and q["expected"]==60)
            rows[98+4*i] = dict(q,source_case=q["case_id"],source_trial="mid-v50",modality="image")
        t.training_sources(rows)

    def test_anchor_stream_drift(self):
        for index in (0,1,3):
            rows = self.rows[:]
            rows[index],rows[index+4] = rows[index+4],rows[index]
            with self.subTest(index=index),self.assertRaisesRegex(ValueError,"anchor stream"):
                t.training_sources(rows)

    def test_altered_question_or_target(self):
        for i,key,value in ((2,"unit","unit"),(2,"source_case","changed"),(2,"expected",-1),
                            (2,"modality","text"),(2,"value_labels",True),(2,"image_sha256","f"*64),
                            (98,"labels",["changed"]),(98,"question","changed"),(98,"indices",[])):
            with self.subTest(i=i,key=key),self.assertRaisesRegex(ValueError,"changed plain"):
                rows = self.rows[:]
                rows[i] = dict(rows[i],**{key:value})
                t.training_sources(rows)

    def test_wrong_number_of_midpoints(self):
        rows = self.rows[:]
        q = t.read(t.DAY/"mid-v50/data/manifest.jsonl")[-1]
        rows[2] = dict(q,source_case=q["case_id"],source_trial="mid-v50",modality="image")
        with self.assertRaisesRegex(ValueError,"wrong number"):
            t.training_sources(rows)

    def test_early_v50_case_disallowed(self):
        rows = self.rows[:]
        q = t.read(t.DAY/"mid-v50/data/manifest.jsonl")[0]
        rows[98] = dict(q,source_case=q["case_id"],source_trial="mid-v50",modality="image")
        with self.assertRaisesRegex(ValueError,"unregistered"):
            t.training_sources(rows)

    def test_missing_question(self):
        with self.assertRaisesRegex(ValueError,"missing"):
            t.training_sources(self.rows[:-1])

    def test_labels_are_new(self):
        names = {name for g in t.sources(t.DAY/"fractions-v60").values() for name in g["labels"]}
        self.assertEqual(len(names),80)
        self.assertFalse(names & self.state[3])

    def test_cannot_open_on_development_veto(self):
        with patch.object(t,"verify_stage",return_value=({},None)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.blocked,self.proofs)), \
             patch.object(t,"design") as design, TemporaryDirectory() as temp:
            trial = Path(temp)/"fractions-v60"
            with self.assertRaisesRegex(ValueError,"declined"):
                t.panel(trial)
            design.assert_not_called()
            self.assertFalse(trial.exists())

    def test_wrong_previous_verdict(self):
        plan = dict(previous_stop="transfer.json",previous_gate="may_check_reload",
                    previous_digest=self.proofs["final-v54"]["digest"])
        with patch.object(t,"verify_stage",return_value=(plan,self.initial)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.blocked,self.proofs)), \
             patch.object(t,"design") as design, self.assertRaisesRegex(ValueError,"v59 veto"):
            t.panel(t.DAY/"fractions-v60")
        design.assert_not_called()

    def test_geometry_at_archived_positions(self):
        # Use the v59 heights as a fixture without opening a new panel.
        old = t.read(t.V59/"transfer/data"/t.MANIFEST)
        groups = t.sources(t.DAY/"fractions-v60")
        rows = [t.old.substitute(ref,q["values"],q["top_tick"]//q["tick_step"],groups,"v60")
                for ref,q in zip(t.read(t.TEMPLATES),old,strict=True)]
        layout,ticks = t.geometry(rows,groups)
        self.assertEqual([q["expected"] for q in rows],[q["expected"] for q in old])
        self.assertEqual({v["min_spacing"] for v in ticks.values()},{14})
        self.assertGreater(min(c["min_axis_data_gap"] for c in layout["charts"].values()),0)


if __name__=="__main__":
    main()
