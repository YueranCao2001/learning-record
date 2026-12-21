"""Validate v66 training provenance and the frozen v65 veto without opening a panel."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import transfer_shift_v66 as t


class ShiftTraining(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = t.read(t.DAY/"shift-v66/data/manifest.jsonl")

    def test_views_are_aligned(self):
        t.training_sources(self.rows)
        for i in range(32):
            group = self.rows[i*9:i*9+9]
            self.assertEqual([q["view"] for q in group[::3]],["coarse","dense","shift"])
            self.assertEqual(len({q["image_sha256"] for q in group}),3)
            self.assertEqual(len({q["expected"] for q in group[2::3]}),1)
            self.assertEqual(len({q["expected"] for q in group[::3]}),2)

    def test_reject_edited_training(self):
        for i,key in ((0,"task"),(1,"point"),(2,"operands"),(3,"view"),(4,"read_label"),
                      (5,"operand_labels"),(6,"image_sha256"),(7,"expected"),(287,"split")):
            with self.subTest(i=i,key=key),self.assertRaises(ValueError):
                rows = self.rows[:]
                rows[i] = dict(rows[i],**{key:"drift"})
                t.training_sources(rows)

    def test_reject_duplicate_or_missing_rows(self):
        for rows in (self.rows[:-1],self.rows[:-1]+self.rows[:1]):
            with self.assertRaisesRegex(ValueError,"coverage"):
                t.training_sources(rows)


class ReplayV65(TestCase):
    def test_previous_header_and_grid(self):
        frozen = t.load(t.V65/"transfer/data/audit.json")
        self.assertEqual(t.expected_grid(frozen),[1,32,48])
        with self.assertRaisesRegex(ValueError,"scope"):
            t.score(t.V65,frozen,True)

    def test_previous_prompt_lengths_are_paired(self):
        folder = t.V65/"transfer"
        manifest = folder/"data"/t.MANIFEST
        cases = t.read_cases(manifest)
        frozen = t.load(folder/"data/audit.json")
        grid = t.expected_grid(frozen)
        ref = t.load(t.REFERENCE)
        _,lengths,_ = t.run_inputs(folder/"base",cases,ref,None,manifest,grid)
        self.assertEqual(t.sha256(t.encode(lengths)).hexdigest(),
                         t.load(t.V65/"scores/transfer.json")["prompt_lengths_sha256"])
        lengths[next(iter(lengths))] += 1
        with self.assertRaisesRegex(ValueError,"unequal prompt lengths"):
            t.run_inputs(folder/"repair",cases,ref,frozen["sources"]["adapter"],manifest,grid,lengths)


class ShiftHistory(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref,cls.initial = t.history_lock()
        with redirect_stdout(StringIO()):
            cls.state,cls.forbidden,cls.stops = t.previous_panels(cls.ref,cls.initial)

    def test_pinned_lineage(self):
        self.assertNotEqual(self.ref,self.initial)
        self.assertEqual(self.initial,t.load(t.V65/"train/s032/train-receipt.json")["artifact_sha256"])
        self.assertIn(self.initial["adapter_model.safetensors"],self.forbidden)
        self.assertEqual(self.ref,t.load(t.DAY/"contrast-v48/train/contrast/train-receipt.json")["artifact_sha256"])
        self.assertFalse(any("matched" in item.split("/") for item in t.HISTORY_FILES))
        with patch.object(t,"HISTORY_FILES",t.HISTORY_FILES[:-1]),self.assertRaisesRegex(ValueError,"historical"):
            t.history_lock()
        for step in ("s032","s008"):
            rec = t.load(t.V65/"train"/step/"train-receipt.json")
            self.assertIn(rec["artifact_sha256"]["adapter_model.safetensors"],self.forbidden)

    def test_v65_difference_veto_and_panel_retained(self):
        self.assertEqual(self.stops[t.V65.name],dict(stage="transfer",digest=t.sha(t.V65/"scores/transfer.json")))
        for key,path in (("v65",t.V65/"data/manifest.jsonl"),("v65_transfer",t.V65/"transfer/data"/t.MANIFEST)):
            self.assertEqual(t.sha(path),self.state[-1][key])
            self.assertTrue(t.cooccurrences(t.read(path))<=self.state[0])
        names = {name for group in t.sources(t.DAY/"shift-v66").values() for name in group["labels"]}
        self.assertEqual(len(names),80)
        self.assertFalse(names & self.state[3])

    def test_new_training_is_registered_once(self):
        root = t.DAY/"shift-v66"
        rows = t.read(root/"data/manifest.jsonl")
        state = tuple(q.copy() for q in self.state)
        plan = t.load(t.P/"shift-plan-v66.json")
        t.add_training(state,root,plan)
        self.assertEqual(state[-1]["v66"],plan["manifest"])
        self.assertEqual(state[0],self.state[0]|t.cooccurrences(rows))
        self.assertEqual(state[1]-self.state[1],{tuple(q["values"]) for q in rows})
        self.assertEqual(state[2]-self.state[2],{q["image_sha256"] for q in rows})
        self.assertEqual(state[3]-self.state[3],{label for q in rows for label in q["labels"]})
        self.assertEqual(tuple(map(len,state[1:4])),(4379,6330,2633))
        names = {name for group in t.sources(root).values() for name in group["labels"]}
        self.assertFalse(names & state[3])
        with self.assertRaisesRegex(ValueError,"training target"):
            t.add_training(state,root,plan)

    def test_reject_collision_before_registration(self):
        root = t.DAY/"shift-v66"
        rows = t.read(root/"data/manifest.jsonl")
        pin = t.sha(root/"data/manifest.jsonl")
        for i,value in enumerate((tuple(rows[2]["operands"]),tuple(rows[0]["values"]),
                                  rows[0]["image_sha256"],rows[0]["labels"][0])):
            state = tuple(q.copy() for q in self.state)
            state[i].add(value)
            with self.subTest(field=i),self.assertRaisesRegex(ValueError,"training target|training overlap"):
                t.register_training(state,rows,pin)
            self.assertNotIn("v66",state[-1])
            self.assertEqual(state[0]-self.state[0],{value} if i==0 else set())

    def test_no_design_after_development_veto(self):
        with patch.object(t,"verify_stage",return_value=({},None)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.forbidden,self.stops)), \
             patch.object(t.endpoints,"design") as design, TemporaryDirectory() as temp:
            trial = Path(temp)/"shift-v66"
            with self.assertRaisesRegex(ValueError,"declined"):
                t.panel(trial)
            design.assert_not_called()
            self.assertFalse(trial.exists())

    def test_wrong_veto_digest(self):
        plan = dict(previous_stop="transfer.json",previous_gate="may_check_reload",
                    previous_digest=self.stops["endpoints-v61"]["digest"])
        with patch.object(t,"verify_stage",return_value=(plan,self.initial)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.forbidden,self.stops)), \
             patch.object(t.endpoints,"design") as design, self.assertRaisesRegex(ValueError,"v65 veto"):
            t.panel(t.DAY/"shift-v66")
        design.assert_not_called()


if __name__=="__main__":
    main()
