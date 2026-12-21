"""Check v63 controls and historical vetoes without designing any new question."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import transfer_range_v63 as t


class RangeTraining(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = t.DAY/"range-v63"
        cls.rows = t.read(cls.root/"data/manifest.jsonl")
        cls.control = t.read(t.V62/"data/manifest.jsonl")

    def test_only_twelve_difference_triplets_changed(self):
        t.training_sources(self.rows)
        changed = [i for i,(a,b) in enumerate(zip(self.rows,self.control,strict=True)) if a!=b]
        self.assertEqual(changed,[i+j for i in range(0,72,6) for j in (2,4,5)])
        for start in range(0,72,6):
            q = self.rows[start+2]
            high,low = self.rows[start+4:start+6]
            self.assertEqual(q["expected"],high["expected"]-low["expected"])
            self.assertEqual({x["source_case"] for x in (high,low)},{q["case_id"]})
            self.assertEqual(q["source_trial"],"pairs-v49")

    def test_preserved_rows_are_immutable(self):
        for i in (0,1,3,69,72,74,191):
            with self.subTest(i=i),self.assertRaisesRegex(ValueError,"control|tail"):
                rows = self.rows[:]
                rows[i] = dict(rows[i],expected=-1)
                t.training_sources(rows)

    def test_source_and_reads_are_immutable(self):
        for i,key in ((2,"source_case"),(2,"source_trial"),(2,"image_sha256"),(2,"question"),
                      (4,"read_label"),(5,"point"),(70,"source_case"),(71,"expected")):
            with self.subTest(i=i,key=key),self.assertRaisesRegex(ValueError,"v49 source|endpoint"):
                rows = self.rows[:]
                rows[i] = dict(rows[i],**{key:"drift"})
                t.training_sources(rows)

    def test_chart_type_and_step_must_match_control(self):
        q = self.rows[2]
        for changed in (dict(chart_type="other"),dict(tick_step=q["tick_step"]*2)):
            with self.subTest(changed=changed),self.assertRaisesRegex(ValueError,"chart or tick"):
                t.validate_range(q,dict(q,**changed))

    def test_reject_small_or_integral_gaps(self):
        raw = t.read(t.V49/"data/manifest.jsonl")
        plain = [q for q in raw if q["task"]=="difference" and not q["value_labels"]]
        small = next(q for q in plain if q["expected"]<=q["tick_step"])
        integral = next(q for q in plain if q["expected"]>q["tick_step"] and q["expected"]%q["tick_step"]==0)
        for q in (small,integral):
            with self.subTest(case=q["case_id"]),self.assertRaisesRegex(ValueError,"wrong range"):
                t.validate_range(q,q)


class RangeHistory(TestCase):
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
            rec = t.load(t.V62/"train"/step/"train-receipt.json")
            self.assertIn(rec["artifact_sha256"]["adapter_model.safetensors"],self.forbidden)

    def test_v62_regression_and_panel_retained(self):
        self.assertEqual(self.stops[t.V62.name],dict(stage="regression",digest=t.sha(t.V62/"scores/regression.json")))
        for key,path in (("v62",t.V62/"data/manifest.jsonl"),("v62_transfer",t.V62/"transfer/data"/t.MANIFEST)):
            self.assertEqual(t.sha(path),self.state[-1][key])
            self.assertTrue(t.cooccurrences(t.read(path))<=self.state[0])
        names = {name for group in t.sources(t.DAY/"range-v63").values() for name in group["labels"]}
        self.assertEqual(len(names),80)
        self.assertFalse(names & self.state[3])

    def test_training_only_reuses_known_images(self):
        state = self.state[:-1]+(dict(self.state[-1]),)
        plan = t.load(t.P/"range-plan-v63.json")
        t.add_training(state,t.DAY/"range-v63",plan)
        self.assertEqual(state[-1]["v63"],plan["manifest"])
        self.assertEqual(tuple(map(len,state[:4])),(17123,4267,6138,2233))

    def test_no_design_after_development_veto(self):
        with patch.object(t,"verify_stage",return_value=({},None)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.forbidden,self.stops)), \
             patch.object(t.endpoints,"design") as design, TemporaryDirectory() as temp:
            trial = Path(temp)/"range-v63"
            with self.assertRaisesRegex(ValueError,"declined"):
                t.panel(trial)
            design.assert_not_called()
            self.assertFalse(trial.exists())

    def test_wrong_veto_digest(self):
        plan = dict(previous_stop="regression.json",previous_gate="may_open_fresh",
                    previous_digest=self.stops["endpoints-v61"]["digest"])
        with patch.object(t,"verify_stage",return_value=(plan,self.initial)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.forbidden,self.stops)), \
             patch.object(t.endpoints,"design") as design, self.assertRaisesRegex(ValueError,"v62 veto"):
            t.panel(t.DAY/"range-v63")
        design.assert_not_called()


if __name__=="__main__":
    main()
