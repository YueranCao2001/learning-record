"""Validate v65 training provenance and the frozen v64 veto without opening a panel."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import transfer_repair_v65 as t


class RepairTraining(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = t.read(t.DAY/"repair-v65/data/manifest.jsonl")

    def test_exact_source_and_interleave(self):
        t.training_sources(self.rows)
        pool = {q["case_id"]:q for q in t.read(t.V49/"data/manifest.jsonl")}
        self.assertEqual(self.rows,[pool[q["case_id"]] for q in self.rows])
        self.assertEqual([(q["chart_type"],q["tick_step"]) for q in self.rows[::2]],
                         [("bar",10),("bar",20),("line",10),("line",20)]*8)
        for i in range(0,64,2):
            high,low = self.rows[i:i+2]
            self.assertEqual(high["image_sha256"],low["image_sha256"])
            self.assertGreater(high["expected"],low["expected"])
            self.assertEqual([high["point"],low["point"]],high["indices"])

    def test_reject_edit_or_extra_fields(self):
        for i,key in ((0,"task"),(1,"point"),(2,"image_sha256"),(3,"question"),(9,"modality"),
                      (11,"source_case"),(17,"view"),(31,"expected"),(63,"split")):
            with self.subTest(i=i,key=key),self.assertRaisesRegex(ValueError,"v49 source"):
                rows = self.rows[:]
                rows[i] = dict(rows[i],**{key:"drift"})
                t.training_sources(rows)

    def test_reject_swapped_endpoints_and_wrong_scene_order(self):
        for a,b in ((0,1),(0,2),(2,10),(7,63)):
            with self.subTest(a=a,b=b),self.assertRaisesRegex(ValueError,"v49 source"):
                rows = self.rows[:]
                rows[a],rows[b] = rows[b],rows[a]
                t.training_sources(rows)

    def test_reject_repeated_endpoint(self):
        with self.assertRaisesRegex(ValueError,"duplicate"):
            t.training_sources(self.rows[:-1]+self.rows[:1])


class ReplayV64(TestCase):
    def test_previous_header_and_grid(self):
        frozen = t.load(t.V64/"transfer/data/audit.json")
        self.assertEqual(t.expected_grid(frozen),[1,32,48])
        with self.assertRaisesRegex(ValueError,"scope"):
            t.score(t.V64,frozen,True)

    def test_previous_prompt_lengths_are_paired(self):
        folder = t.V64/"transfer"
        manifest = folder/"data"/t.MANIFEST
        cases = t.read_cases(manifest)
        frozen = t.load(folder/"data/audit.json")
        grid = t.expected_grid(frozen)
        ref = t.load(t.REFERENCE)
        _,lengths,_ = t.run_inputs(folder/"base",cases,ref,None,manifest,grid)
        self.assertEqual(t.sha256(t.encode(lengths)).hexdigest(),
                         t.load(t.V64/"scores/transfer.json")["prompt_lengths_sha256"])
        lengths[next(iter(lengths))] += 1
        with self.assertRaisesRegex(ValueError,"unequal prompt lengths"):
            t.run_inputs(folder/"center",cases,ref,frozen["sources"]["adapter"],manifest,grid,lengths)


class RepairHistory(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref,cls.initial = t.history_lock()
        with redirect_stdout(StringIO()):
            cls.state,cls.forbidden,cls.stops = t.previous_panels(cls.ref,cls.initial)

    def test_pinned_lineage(self):
        self.assertNotEqual(self.ref,self.initial)
        self.assertEqual(self.initial,t.load(t.V50/"train/s264/train-receipt.json")["artifact_sha256"])
        self.assertIn(self.initial["adapter_model.safetensors"],self.forbidden)
        self.assertEqual(self.ref,t.load(t.DAY/"contrast-v48/train/contrast/train-receipt.json")["artifact_sha256"])
        self.assertFalse(any("matched" in item.split("/") for item in t.HISTORY_FILES))
        with patch.object(t,"HISTORY_FILES",t.HISTORY_FILES[:-1]),self.assertRaisesRegex(ValueError,"historical"):
            t.history_lock()
        for step in ("s032","s008"):
            rec = t.load(t.V64/"train"/step/"train-receipt.json")
            self.assertIn(rec["artifact_sha256"]["adapter_model.safetensors"],self.forbidden)

    def test_v64_read_veto_and_panel_retained(self):
        self.assertEqual(self.stops[t.V64.name],dict(stage="transfer",digest=t.sha(t.V64/"scores/transfer.json")))
        for key,path in (("v64",t.V64/"data/manifest.jsonl"),("v64_transfer",t.V64/"transfer/data"/t.MANIFEST)):
            self.assertEqual(t.sha(path),self.state[-1][key])
            self.assertTrue(t.cooccurrences(t.read(path))<=self.state[0])
        names = {name for group in t.sources(t.DAY/"repair-v65").values() for name in group["labels"]}
        self.assertEqual(len(names),80)
        self.assertFalse(names & self.state[3])

    def test_training_only_reuses_known_images(self):
        state = self.state[:-1]+(dict(self.state[-1]),)
        plan = t.load(t.P/"repair-plan-v65.json")
        t.add_training(state,t.DAY/"repair-v65",plan)
        self.assertEqual(state[-1]["v65"],plan["manifest"])
        self.assertEqual(tuple(map(len,state[:4])),(17396,4299,6202,2393))

    def test_no_design_after_development_veto(self):
        with patch.object(t,"verify_stage",return_value=({},None)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.forbidden,self.stops)), \
             patch.object(t.endpoints,"design") as design, TemporaryDirectory() as temp:
            trial = Path(temp)/"repair-v65"
            with self.assertRaisesRegex(ValueError,"declined"):
                t.panel(trial)
            design.assert_not_called()
            self.assertFalse(trial.exists())

    def test_wrong_veto_digest(self):
        plan = dict(previous_stop="transfer.json",previous_gate="may_check_reload",
                    previous_digest=self.stops["endpoints-v61"]["digest"])
        with patch.object(t,"verify_stage",return_value=(plan,self.initial)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.forbidden,self.stops)), \
             patch.object(t.endpoints,"design") as design, self.assertRaisesRegex(ValueError,"v64 veto"):
            t.panel(t.DAY/"repair-v65")
        design.assert_not_called()


if __name__=="__main__":
    main()
