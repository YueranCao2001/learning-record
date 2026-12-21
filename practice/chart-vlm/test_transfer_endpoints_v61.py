"""Check v61 against the consumed v60 records, without generating a new transfer."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

from score_endpoints_v61 import extend
import transfer_endpoints_v61 as t


class EndpointTransfer(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref,cls.initial = t.history_lock()
        with redirect_stdout(StringIO()):
            cls.state,cls.forbidden,cls.stops = t.previous_panels(cls.ref,cls.initial)
        src = t.read(t.V60/"data/manifest.jsonl")
        cls.rows = []
        for start in range(0,len(src),4):
            cls.rows.extend(src[start:start+4])
            cls.rows.extend(extend(src[start+2],j) for j in (0,1))

    def test_frozen_lineage(self):
        self.assertEqual(self.ref,self.initial)
        self.assertEqual(self.ref,t.load(t.DAY/"contrast-v48/train/contrast/train-receipt.json")["artifact_sha256"])
        with patch.object(t,"HISTORY_FILES",t.HISTORY_FILES[:-1]),self.assertRaisesRegex(ValueError,"historical"):
            t.history_lock()

    def test_v60_no_transfer(self):
        self.assertEqual(self.stops["fractions-v60"],dict(stage="dev",digest=t.sha(t.V60/"scores/dev.json")))
        self.assertNotIn("v60_transfer",self.state[-1])
        for arm in ("s032","s008"):
            rec = t.load(t.V60/"train"/arm/"train-receipt.json")
            self.assertIn(rec["artifact_sha256"]["adapter_model.safetensors"],self.forbidden)

    def test_historical_pairs_retained(self):
        prior = t.read(t.V59/"transfer/data"/t.MANIFEST)
        self.assertTrue(t.cooccurrences(prior)<=self.state[0])
        self.assertTrue(t.cooccurrences(self.rows)<=self.state[0])

    def test_control_and_endpoint_identity(self):
        t.training_sources(self.rows)
        for c,high,low in zip(self.rows[2::6],self.rows[4::6],self.rows[5::6],strict=True):
            self.assertEqual(high["expected"]-low["expected"],c["expected"])
            self.assertEqual({high["source_case"],low["source_case"]},{c["case_id"]})

    def test_control_order_must_not_change(self):
        rows = self.rows[:]
        rows[0],rows[1] = rows[1],rows[0]
        with self.assertRaisesRegex(ValueError,"control"):
            t.training_sources(rows)

    def test_reject_bad_endpoints(self):
        for key,value in (("source_case","changed"),("point",-1),("expected",-1),("role","low"),
                          ("question","contains a hint"),("image_sha256","0"*64),("unit",None)):
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,"endpoint"):
                rows = self.rows[:]
                rows[4] = dict(rows[4],**{key:value})
                t.training_sources(rows)

    def test_duplicate_endpoint(self):
        rows = self.rows[:]
        rows[4] = rows[5]
        with self.assertRaisesRegex(ValueError,"duplicate"):
            t.training_sources(rows)

    def test_categories_are_unused(self):
        names = {name for group in t.sources(t.DAY/"endpoints-v61").values() for name in group["labels"]}
        self.assertEqual(len(names),80)
        self.assertFalse(names & self.state[3])

    def test_development_veto_precedes_any_question_design(self):
        with patch.object(t,"verify_stage",return_value=({},None)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.forbidden,self.stops)), \
             patch.object(t,"design") as design, TemporaryDirectory() as temp:
            trial = Path(temp)/"endpoints-v61"
            with self.assertRaisesRegex(ValueError,"declined"):
                t.panel(trial)
            design.assert_not_called()
            self.assertFalse(trial.exists())

    def test_wrong_prior_verdict(self):
        plan = dict(previous_stop="dev.json",previous_gate="may_check_transfer",
                    previous_digest=self.stops["joint-v56"]["digest"])
        with patch.object(t,"verify_stage",return_value=(plan,self.initial)), \
             patch.object(t,"previous_panels",return_value=(self.state,self.forbidden,self.stops)), \
             patch.object(t,"design") as design, self.assertRaisesRegex(ValueError,"v60 veto"):
            t.panel(t.DAY/"endpoints-v61")
        design.assert_not_called()


if __name__=="__main__":
    main()
