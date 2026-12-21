"""Use only historical charts to exercise the v59 transfer protocol."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

from score_replay_v57 import image
import transfer_balance_v59 as t


class BalanceTransfer(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference,cls.initial = t.history_lock()
        with redirect_stdout(StringIO()):
            cls.state,cls.blocked,cls.proofs = t.previous_panels(cls.reference,cls.initial)
        # Exercise provenance independently of the trainer's exact shuffle.
        pairs = t.read(t.V49/"data/manifest.jsonl")
        plain = t.read(t.DAY/"mid-v50/data/manifest.jsonl")
        marked = t.read(t.DAY/"recall-v51/data/manifest.jsonl")
        cls.rows = []
        for i in range(32):
            group = (pairs[4*i+3],pairs[4*i+1],image(plain[4*i]),marked[i])
            origins = ("pairs-v49","pairs-v49","mid-v50","recall-v51")
            cls.rows.extend(dict(q,source_case=q["case_id"],source_trial=key,modality="image")
                            for q,key in zip(group,origins,strict=True))

    def test_historical_lock(self):
        self.assertEqual(len(t.HISTORY_FILES),696)
        with patch.object(t,"HISTORY_FILES",t.HISTORY_FILES[:-1]),self.assertRaisesRegex(ValueError,"historical"):
            t.history_lock()

    def test_initial_and_reference(self):
        self.assertNotEqual(self.reference,self.initial)
        self.assertEqual(self.reference,t.load(t.DAY/"contrast-v48/train/contrast/train-receipt.json")["artifact_sha256"])
        self.assertEqual(self.initial,t.load(t.V58/"train/s016/train-receipt.json")["artifact_sha256"])
        for adapter in (self.reference,self.initial):
            self.assertIn(adapter["adapter_model.safetensors"],self.blocked)

    def test_v58_veto_is_retained(self):
        self.assertEqual(self.proofs["unit-v58"],{"stage":"transfer","digest":t.sha(t.V58/"scores/transfer.json")})
        report = t.load(t.V58/"scores/transfer.json")
        self.assertEqual(report["transfer_checks"],{"axis":True,"labels":False,"probes":True})
        self.assertEqual(report["metrics"]["labels"]["formatted"]["correct"],{"base":21,"unit":19})
        with self.assertRaisesRegex(ValueError,"transfer failed"):
            t.reload_check(t.V58,report,True)

    def test_inventory_includes_distractors(self):
        rows = t.read(t.V58/"transfer/data"/t.MANIFEST)
        self.assertEqual(tuple(map(len,self.state[:4])),(16708,4219,6042,1993))
        self.assertEqual(list(self.state[-1])[-2:],["v58","v58_transfer"])
        self.assertTrue(t.cooccurrences(rows)<=self.state[0])
        self.assertTrue({q["image_sha256"] for q in rows}<=self.state[2])
        with self.assertRaisesRegex(ValueError,"repeated"):
            t.add_panel(deepcopy(self.state),t.V58)

    def test_original_training_sources(self):
        t.training_sources(self.rows)

    def test_tampered_training_data(self):
        for i,key,value in ((0,"unit","人"),(1,"source_case","not-present"),(2,"expected",-1),
                            (3,"modality","text"),(0,"source_trial","mid-v50"),(3,"value_labels",False),
                            (2,"values",[1,2,3,4,5]),(1,"image_sha256","0"*64),(3,"question","changed")):
            with self.subTest(i=i,key=key),self.assertRaisesRegex(ValueError,"unregistered"):
                rows = self.rows[:]
                rows[i] = dict(rows[i],**{key:value})
                t.training_sources(rows)

    def test_derived_label_order(self):
        rows = self.rows[:]
        rows[2] = dict(rows[2],labels=rows[2]["labels"][::-1])
        with self.assertRaisesRegex(ValueError,"v50 source labels"):
            t.training_sources(rows)

    def test_unregistered_v50_examples(self):
        rows = self.rows[:]
        late = t.read(t.DAY/"mid-v50/data/manifest.jsonl")[-1]
        rows[2] = dict(late,source_case=late["case_id"],source_trial="mid-v50",modality="image")
        with self.assertRaisesRegex(ValueError,"unregistered"):
            t.training_sources(rows)

    def test_missing_question(self):
        with self.assertRaisesRegex(ValueError,"missing"):
            t.training_sources(self.rows[:-1])

    def test_different_source_images(self):
        rows = self.rows[:]
        rows[1],rows[5] = rows[5],rows[1]
        with self.assertRaisesRegex(ValueError,"unpaired"):
            t.training_sources(rows)

    def test_labels_are_new(self):
        names = {name for g in t.sources(t.DAY/"balance-v59").values() for name in g["labels"]}
        self.assertEqual(len(names),80)
        self.assertFalse(names & self.state[3])

    def test_cannot_open_on_development_veto(self):
        with patch.object(t,"verify_stage",return_value=({},None)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.blocked,self.proofs)), \
             patch.object(t,"design") as design, TemporaryDirectory() as temp:
            trial = Path(temp)/"balance-v59"
            with self.assertRaisesRegex(ValueError,"declined"):
                t.panel(trial)
            design.assert_not_called()
            self.assertFalse(trial.exists())

    def test_wrong_previous_verdict(self):
        plan = dict(previous_stop="transfer.json",previous_gate="may_check_reload",
                    previous_digest=self.proofs["final-v54"]["digest"])
        with patch.object(t,"verify_stage",return_value=(plan,self.initial)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.blocked,self.proofs)), \
             patch.object(t,"design") as design, self.assertRaisesRegex(ValueError,"v58 veto"):
            t.panel(t.DAY/"balance-v59")
        design.assert_not_called()

    def test_geometry_at_archived_positions(self):
        # Use the v58 heights as a fixture without opening a new panel.
        old = t.read(t.V58/"transfer/data"/t.MANIFEST)
        groups = t.sources(t.DAY/"balance-v59")
        rows = [t.old.substitute(ref,q["values"],q["top_tick"]//q["tick_step"],groups,"v59")
                for ref,q in zip(t.read(t.TEMPLATES),old,strict=True)]
        layout,ticks = t.geometry(rows,groups)
        self.assertEqual([q["expected"] for q in rows],[q["expected"] for q in old])
        self.assertEqual({v["min_spacing"] for v in ticks.values()},{14})
        self.assertGreater(min(c["min_axis_data_gap"] for c in layout["charts"].values()),0)


if __name__=="__main__":
    main()
