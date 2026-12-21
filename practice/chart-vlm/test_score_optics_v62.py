"""Check optics-only updates against the matched endpoint control, without running a model."""
from copy import deepcopy
from unittest import TestCase, main
from unittest.mock import patch

import score_optics_v62 as t


class Optics(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = t.DAY/"optics-v62"
        cls.plan,cls.rows,cls.start = t.inputs(cls.root)

    def test_identical_source(self):
        for key in ("manifest.jsonl","audit.json"):
            self.assertEqual(t.sha(self.root/"data"/key),t.sha(t.CONTROL/"data"/key))
        self.assertEqual(len(t.groups(self.rows,self.root.name)),32)
        self.assertEqual(self.plan["initial"],self.start["artifact_sha256"])
        self.assertEqual(self.plan["weights"],t.load(t.P/"endpoints-plan-v61.json")["weights"])

    def test_previous_veto(self):
        prior=t.CONTROL/"scores"/self.plan["previous_stop"]
        self.assertFalse(t.load(prior)[self.plan["previous_gate"]])
        self.assertEqual(t.sha(prior),self.plan["previous_digest"])

    def test_actual_receipts(self):
        for k in self.plan["arms"]:
            rec=t.receipt(self.root,k,self.plan,self.rows,self.start,True)
            self.assertEqual(rec["factors_before"],self.start["factors_after"])
            self.assertNotEqual(rec["factors_after"]["vision"], rec["factors_before"]["vision"])
            self.assertEqual(rec["factors_after"]["language"], t.vision.PARENT_PARAMETERS)
            self.assertEqual(rec["trainable_parameters"],196608)
            self.assertEqual(rec["optimizer"]["lr"],5e-5)
            self.assertEqual(rec["training_cases"],6*rec["steps"])

    def reject(self,mutate):
        folder=self.root/"train/s008/train-receipt.json"
        load=t.load
        modified=deepcopy(load(folder))
        mutate(modified)
        with patch.object(t,"load",side_effect=lambda f: modified if f==folder else load(f)):
            with self.assertRaises(ValueError):
                t.receipt(self.root,"s008",self.plan,self.rows,self.start,True)

    def test_language_must_be_frozen(self):
        self.reject(lambda r: r["factors_after"].update(language="other"))

    def test_vision_must_change(self):
        self.reject(lambda r: r["factors_after"].update(vision=r["factors_before"]["vision"]))

    def test_gradient_check(self):
        self.reject(lambda r: r.update(first_step_visual_gradient_check=False))

    def test_wrong_parameter_count(self):
        self.reject(lambda r: r.update(trainable_parameters=3407872))

    def test_prefix_shuffle(self):
        self.reject(lambda r: r["step_logs"][0]["ids"].reverse())

    def test_control_mismatch(self):
        self.reject(lambda r: r["step_logs"][0]["tokens"].__setitem__(2,1))


if __name__ == "__main__":
    main()
