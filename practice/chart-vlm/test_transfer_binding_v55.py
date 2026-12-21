"""Guard the v55/v56 gates using only old charts and frozen receipts."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import transfer_binding_v55 as t


class BindingTransfer(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = t.previous_panels()
        cls.old = t.read(t.V54/"transfer/data"/t.MANIFEST)
        cls.v49 = t.read(t.V49/"data/manifest.jsonl")
        cls.coarse = cls.v49[0]
        cls.example = [dict(cls.coarse, case_id=f"input-{i}", source_case=cls.coarse["case_id"],
                            modality="text" if i else "image") for i in range(4)]

    def test_historical_binding(self):
        reference, initial = t.history_lock()
        self.assertEqual(reference,initial)
        self.assertEqual(reference,t.load(t.DAY/"contrast-v48/train/contrast/train-receipt.json")["artifact_sha256"])
        self.assertEqual(len(t.HISTORY_FILES),607)

    def test_truncated_registry(self):
        with patch.object(t,"HISTORY_FILES",t.HISTORY_FILES[:-1]),self.assertRaisesRegex(ValueError,"historical"):
            t.history_lock()

    def test_registered_adapters(self):
        blocked = t.prior_weights()
        for trial in t.old.ORDER:
            for arm in t.old.STOPS[trial]:
                rec = t.load(t.DAY/trial/"train"/arm/"train-receipt.json")
                self.assertIn(rec["artifact_sha256"]["adapter_model.safetensors"],blocked)

    def test_v54_distractors_are_also_blocked(self):
        visible, series, images, labels, _, source = self.state
        path = t.V54/"transfer/data"/t.MANIFEST
        self.assertEqual(source["v54_transfer"],t.sha(path))
        self.assertEqual(len(visible),16430)
        targets = {tuple(q["operands"]) for q in self.old if q["task"]=="difference"}
        observed = t.cooccurrences(self.old)
        self.assertGreater(len(observed),len(targets))
        self.assertTrue(targets <= observed <= visible)
        self.assertTrue({tuple(q["values"]) for q in self.old} <= series)
        self.assertTrue({q["image_sha256"] for q in self.old} <= images)
        self.assertTrue({k for q in self.old for k in q["labels"]} <= labels)

    def test_old_transfer_cannot_be_added_twice(self):
        with self.assertRaisesRegex(ValueError,"repeated"):
            t.add_panel(deepcopy(self.state),t.V54)

    def test_repeated_training_views_allowed(self):
        t.training_sources(self.example)

    def test_training_identity(self):
        for key, item in (("image_sha256","0"*64), ("image_path","unregistered.png"),
                          ("labels",["different"]), ("values",[0]*5),
                          ("source_case",self.old[0]["case_id"]), ("split","dev")):
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,"source"):
                t.training_sources([*self.example[:3],dict(self.example[-1],**{key:item})])

    def test_mixed_tasks_required(self):
        with self.assertRaisesRegex(ValueError,"modalities"):
            t.training_sources([dict(q,modality="image") for q in self.example])

    def test_no_duplicate_training_rows(self):
        with self.assertRaisesRegex(ValueError,"duplicate"):
            t.training_sources(self.example*2)

    def test_labels_are_all_new(self):
        names = [name for trial in t.ORDER for group in t.sources(t.DAY/trial).values()
                 for name in group["labels"]]
        self.assertEqual(len(names),160)
        self.assertEqual(len(set(names)),160)
        self.assertFalse(set(names) & self.state[3])

    def test_category_geometry_on_historical_values(self):
        templates = t.read(t.TEMPLATES)
        # Use archived v54 positions. This test never searches or opens an unused transfer panel.
        for trial in t.ORDER:
            groups = t.sources(t.DAY/trial)
            version = trial.split("-")[1]
            qs = [t.old.substitute(ref,q["values"],q["top_tick"]//q["tick_step"],groups,version)
                  for ref,q in zip(templates,self.old,strict=True)]
            geometry,ticks = t.geometry(qs,groups)
            self.assertEqual([q["expected"] for q in qs],[q["expected"] for q in self.old])
            self.assertEqual({q["min_spacing"] for q in ticks.values()},{14})
            self.assertGreater(min(m["min_text_gap"] for m in geometry["charts"].values()),0)

    def test_unknown_trial(self):
        with self.assertRaisesRegex(ValueError,"unknown"):
            t.sources(t.V54)

    def test_development_veto(self):
        with TemporaryDirectory() as folder:
            trial = Path(folder)/"bind-v55"
            self.assertEqual(t.prior_veto(trial,None),"dev")
            (trial/"transfer").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError,"after veto"):
                t.prior_veto(trial,None)

    def test_unmatched_prior_adapter(self):
        with self.assertRaisesRegex(ValueError,"prior adapter"):
            t.prior_veto(t.V54,{"adapter_model.safetensors":"1"*64})

    def test_development_cannot_promote_another_trial(self):
        with self.assertRaisesRegex(ValueError,"locked"):
            t.authorize(t.load(t.V54/"scores/dev.json"),"bind")

    def test_original_vetoes_replay(self):
        # Both actual outcomes must still hold with the shared v52 scorer.
        with redirect_stdout(StringIO()):
            root = t.DAY/"mix-v52"
            earlier = t.score(root,t.load(root/"transfer/data/audit.json"),True)
            self.assertFalse(earlier["may_check_reload"])
            with self.assertRaisesRegex(ValueError,"transfer failed"):
                t.reload_check(root,earlier,True)
            actual = t.score(t.V54,t.load(t.V54/"transfer/data/audit.json"),True)
            self.assertEqual(actual["transfer_checks"],{"axis":True,"labels":True,"probes":True})
            again = t.reload_check(t.V54,actual,True)
            self.assertEqual((again["repeat"]["count"],again["repeat"]["changed"]),(48,[]))
            result = t.regression(t.V54,again,True)
            self.assertEqual(result["regression"],{"v3":False})
            self.assertFalse(result["may_open_fresh"])


if __name__=="__main__":
    main()
