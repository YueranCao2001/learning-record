"""Use only archived training and v63 transfer evidence. Never open a new panel."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import transfer_center_v64 as t


class CenterTraining(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = t.read(t.DAY/"center-v64/data/manifest.jsonl")
        cls.control = t.read(t.V63/"data/manifest.jsonl")

    def test_reorder_and_replace(self):
        t.training_sources(self.rows)
        baseline = [q for b in (3,7,0,1,2,4,5,6) for q in self.control[b*24:b*24+24]]
        changed = [i for i,(a,b) in enumerate(zip(self.rows,baseline,strict=True)) if a!=b]
        self.assertEqual(changed,[i+j for i in range(0,48,6) for j in (2,4,5)])
        for start in range(0,48,6):
            q = self.rows[start+2]
            high,low = self.rows[start+4:start+6]
            self.assertEqual(q["expected"],high["expected"]-low["expected"])
            self.assertEqual({x["source_case"] for x in (high,low)},{q["case_id"]})
            self.assertEqual(q["source_trial"],"ruler-v35")
            self.assertEqual(q["position"],"midpoint")

    def test_preserved_rows_are_immutable(self):
        for i in (0,1,3,45,48,74,191):
            with self.subTest(i=i),self.assertRaisesRegex(ValueError,"control|retained"):
                rows = self.rows[:]
                rows[i] = dict(rows[i],expected=-1)
                t.training_sources(rows)

    def test_source_and_reads_are_immutable(self):
        for i,key in ((2,"source_case"),(2,"indices"),(2,"image_sha256"),(2,"question"),
                      (4,"read_label"),(5,"point"),(46,"source_case"),(47,"expected")):
            with self.subTest(i=i,key=key),self.assertRaisesRegex(ValueError,"v35 source|endpoint"):
                rows = self.rows[:]
                rows[i] = dict(rows[i],**{key:"drift"})
                t.training_sources(rows)

    def test_block_order(self):
        rows = self.rows[:48]+self.rows[72:96]+self.rows[48:72]+self.rows[96:]
        with self.assertRaisesRegex(ValueError,"block order"):
            t.training_sources(rows)

    def test_reject_swapped_centers(self):
        rows = self.rows[:]
        for i in (2,4,5):
            rows[i],rows[i+6] = rows[i+6],rows[i]
        with self.assertRaisesRegex(ValueError,"chart type"):
            t.training_sources(rows)


class GridReplay(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = t.V63/"transfer"
        cls.manifest = cls.folder/"data"/t.MANIFEST
        cls.cases = t.read_cases(cls.manifest)
        cls.audit = t.load(cls.folder/"data/audit.json")
        cls.grid = t.expected_grid(cls.audit)
        cls.adapter = cls.audit["sources"]["adapter"]

    def run_model(self,name,grid=None,lengths=None):
        adapter = None if name=="base" else self.adapter
        return t.run_inputs(self.folder/name,self.cases,t.load(t.REFERENCE),adapter,self.manifest,
                            grid or self.grid,lengths)

    def test_canvas_is_fixed_before_scoring(self):
        for intervals,height,h in ((27,480,30),(29,508,32),(30,522,32)):
            record = dict(intervals=intervals,geometry=dict(canvas=[752,height]))
            self.assertEqual(t.expected_grid(record),[1,h,48])
        for n,w,h in ((29,752,480),(30,751,522),(36,752,606)):
            with self.subTest(n=n,w=w,h=h),self.assertRaisesRegex(ValueError,"canvas"):
                t.expected_grid(dict(intervals=n,geometry=dict(canvas=[w,h])))

    def test_v63_exact_replay(self):
        base,lengths,base_run = self.run_model("base")
        self.assertEqual(lengths,t.load(self.folder/"grid.json")["lengths"])
        arm,_,arm_run = self.run_model("range",lengths=lengths)
        official = t.load(t.V63/"scores/transfer.json")
        self.assertEqual(dict(base=base_run,range=arm_run),official["runs"])
        parsed = dict(base=t.parse(self.cases,base),range=t.parse(self.cases,arm))
        rows = [dict(q,outputs={name:table[k] for name,table in parsed.items()}) for k,q in self.cases.items()]
        for key,value in t.summarize(rows,"range").items():
            self.assertEqual(official[key],value)
        self.assertEqual(t.triads(rows),t.load(t.V63/"scores/triad.json"))

    def test_reject_wrong_visual_grid(self):
        with self.assertRaisesRegex(ValueError,"visual grid"):
            self.run_model("base",grid=[1,30,48])

    def test_reject_prompt_drift(self):
        _,lengths,_ = self.run_model("base")
        lengths[next(iter(lengths))] += 1
        with self.assertRaisesRegex(ValueError,"unequal prompt lengths"):
            self.run_model("range",lengths=lengths)

    def test_reject_another_trial(self):
        with self.assertRaisesRegex(ValueError,"scope"):
            t.score(t.V63,self.audit,True)


class CenterHistory(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref,cls.initial = t.history_lock()
        with redirect_stdout(StringIO()):
            cls.state,cls.forbidden,cls.stops = t.previous_panels(cls.ref,cls.initial)

    def test_pinned_lineage(self):
        self.assertEqual(self.ref,self.initial)
        self.assertEqual(self.ref,t.load(t.DAY/"contrast-v48/train/contrast/train-receipt.json")["artifact_sha256"])
        self.assertFalse(any("matched" in item.split("/") for item in t.HISTORY_FILES))
        with patch.object(t,"HISTORY_FILES",t.HISTORY_FILES[:-1]),self.assertRaisesRegex(ValueError,"historical"):
            t.history_lock()
        for step in ("s032","s008"):
            rec = t.load(t.V63/"train"/step/"train-receipt.json")
            self.assertIn(rec["artifact_sha256"]["adapter_model.safetensors"],self.forbidden)

    def test_v63_regression_and_panel_retained(self):
        self.assertEqual(self.stops[t.V63.name],dict(stage="regression",digest=t.sha(t.V63/"scores/regression.json")))
        for key,path in (("v63",t.V63/"data/manifest.jsonl"),("v63_transfer",t.V63/"transfer/data"/t.MANIFEST)):
            self.assertEqual(t.sha(path),self.state[-1][key])
            self.assertTrue(t.cooccurrences(t.read(path))<=self.state[0])
        names = {name for group in t.sources(t.DAY/"center-v64").values() for name in group["labels"]}
        self.assertEqual(len(names),80)
        self.assertFalse(names & self.state[3])

    def test_training_only_reuses_known_images(self):
        state = self.state[:-1]+(dict(self.state[-1]),)
        plan = t.load(t.P/"center-plan-v64.json")
        t.add_training(state,t.DAY/"center-v64",plan)
        self.assertEqual(state[-1]["v64"],plan["manifest"])
        self.assertEqual(tuple(map(len,state[:4])),(17266,4283,6170,2313))

    def test_no_design_after_development_veto(self):
        with patch.object(t,"verify_stage",return_value=({},None)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.forbidden,self.stops)), \
             patch.object(t.endpoints,"design") as design, TemporaryDirectory() as temp:
            trial = Path(temp)/"center-v64"
            with self.assertRaisesRegex(ValueError,"declined"):
                t.panel(trial)
            design.assert_not_called()
            self.assertFalse(trial.exists())

    def test_wrong_veto_digest(self):
        plan = dict(previous_stop="regression.json",previous_gate="may_open_fresh",
                    previous_digest=self.stops["endpoints-v61"]["digest"])
        with patch.object(t,"verify_stage",return_value=(plan,self.initial)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.forbidden,self.stops)), \
             patch.object(t.endpoints,"design") as design, self.assertRaisesRegex(ValueError,"v63 veto"):
            t.panel(t.DAY/"center-v64")
        design.assert_not_called()


if __name__=="__main__":
    main()
