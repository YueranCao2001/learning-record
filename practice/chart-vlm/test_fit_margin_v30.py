"""Synthetic fixed generations for the v30 training-set audit. No model or file writes."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import fit_margin_v30 as f


def set_value(q, m, value, unit=True):
    status = "wrong_unit" if not unit else ("correct" if value == q["expected"] else "wrong_numeric")
    q["outputs"][m] = dict(formatted=dict(status=status, observed=value, unit_correct=unit))


def fixture():
    rows = []
    for i in f.SCENES:
        step = 10 if i <= 8 else 20
        low = 20+i%2
        for regime,gap in zip(f.REGIMES,(2,step,step+10),strict=True):
            key = f"q{i}-{regime}"
            high = low+gap
            q = dict(scene=i,regime=regime,case_id=key,image_path=key,image_sha256=key,
                     question="求差",unit="件",tick_step=step,bins=12,top_tick=12*step,
                     source_group="group",color="red",indices=[0,1],operand_labels=["甲","乙"],
                     chart_type="line",template_family="training",split="train",value_labels=False,
                     task="difference",operands=[high,low],values=[high,low,1,2,98],expected=gap,
                     low_tick=low%step==0,high_tick=high%step==0,prior_incidental=i<=2,outputs={})
            for m in f.ARMS:
                set_value(q,m,gap)
            rows.append(q)
    return rows


class FitTests(unittest.TestCase):
    def setUp(self):
        self.rows = fixture()

    def test_repeat_partial_full_and_increasing_wrong(self):
        for q in self.rows[:3]:
            set_value(q,"base",10)
        set_value(self.rows[3],"base",20)  # non-adjacent repetition
        set_value(self.rows[6],"base",1)
        report = f.summarize(self.rows)
        d = report["triplets"]["models"]["base"]
        self.assertEqual([d[k] for k in f.TESTS],[13,14,2,1,0])
        self.assertEqual(d["repeated_values"],{"10":1,"20":1})
        self.assertEqual(report["scenes"][1]["base"]["repeated"],[dict(value=20,regimes=["sub","multi"])])
        self.assertEqual(report["scenes"][2]["base"]["failures"][0]["expected"],2)
        self.assertEqual(report["groups"]["prior_incidental"]["true"]["n"],6)
        self.assertEqual(report["groups"]["tick_step"]["20"]["n"],24)
        self.assertEqual(report["groups"]["low_tick"]["false"]["n"],24)

    def test_invalid_is_not_a_number(self):
        for q in self.rows[:3]:
            set_value(q,"margin",10,False)
        set_value(self.rows[3],"margin",10)
        set_value(self.rows[5],"margin",10,False)
        d = f.summarize(self.rows)["triplets"]["models"]["margin"]
        self.assertEqual((d["unusable"],d["all_same"],d["any_repeat"]),(2,0,1))
        self.assertEqual(d["strictly_increasing"],14)

    def test_paired_gains_and_svg(self):
        set_value(self.rows[0],"plain",1)
        set_value(self.rows[4],"margin",20)
        report = f.summarize(self.rows)
        diff = report["groups"]["all"]["comparisons"]["plain_to_margin"]
        self.assertEqual(diff["gained_ids"],["q1-sub"])
        self.assertEqual(diff["lost_ids"],["q2-one"])
        delta = report["triplets"]["comparisons"]["all_correct"]["plain_to_margin"]
        self.assertEqual((delta["gained_ids"],delta["lost_ids"]),([1],[2]))
        image = f.svg(report)
        self.assertEqual(image,f.svg(deepcopy(report)))
        self.assertIn("严格递增 / 16",list(ET.fromstring(image).itertext()))

    def test_bad_scene_or_flag(self):
        for field,value in (("regime","sub"),("question","other"),("high_tick",True),
                            ("image_sha256","q1-sub"),("values",[31,21,1,3,98])):
            rows = deepcopy(self.rows)
            rows[1][field] = value
            with self.subTest(field=field),self.assertRaises(ValueError):
                f.summarize(rows)
        with self.assertRaises(ValueError):
            f.summarize(self.rows[:-1])
        self.rows[0]["outputs"]["parent"]["formatted"]["observed"] = 666
        with self.assertRaisesRegex(ValueError,"score changed"):
            f.summarize(self.rows)

    def test_replay_and_receipt_checks(self):
        root = Path("synthetic")
        adapters = {m:{"adapter_config.json":"a"*64,"adapter_model.safetensors":str(i)*64}
                    for i,m in enumerate(f.ARMS[1:],1)}
        dev = dict(candidate="margin",adapters=adapters,receipts={"plain":"plain","margin":"margin"})
        trainer = SimpleNamespace(development=Mock(return_value=dev))
        cases = {q["case_id"]:{k:v for k,v in q.items() if k!="outputs"} for q in self.rows}
        pins = {root/"data/manifest.jsonl":f.MANIFEST,root/"data/audit.json":f.AUDIT,
                f.DESIGN:f.DESIGN_PIN,f.REFERENCE:f.REF_SHA}
        def sha(path):
            return pins.get(path,path.parent.name)
        def load(path):
            if path==f.DESIGN:
                return dict(parent=adapters["parent"])
            if path.name=="train-receipt.json":
                return dict(artifact_sha256=adapters[path.parent.name],manifest_sha256=f.MANIFEST)
            return {}
        drift = False
        def reply(path, inputs, ref, adapter, manifest):
            self.assertEqual(path.parent,root/"fit")
            self.assertEqual(manifest,root/"data/manifest.jsonl")
            self.assertEqual(adapter,adapters.get(path.name))
            sizes = dict.fromkeys(inputs,1+int(drift and path.name=="parent"))
            return {q["case_id"]:q["outputs"][path.name] for q in self.rows},sizes,{}
        with patch.dict("sys.modules",{"train_margin_v30":trainer}),patch.object(f,"load",side_effect=load), \
                patch.object(Path,"read_bytes",side_effect=lambda:f.encode(dev)),patch.object(f,"sha",side_effect=sha), \
                patch.object(f,"read_cases",return_value=cases),patch.object(f,"read_run",side_effect=reply), \
                patch.object(f,"archive") as save:
            report = f.fit(root,False)
            trainer.development.assert_called_once_with(root,True)
            files = save.call_args.args[1]
            self.assertEqual(set(files),{"fit.json","fit.jsonl","fit.svg"})
            self.assertEqual(len(files["fit.jsonl"].splitlines()),48)
            self.assertEqual(report,f.fit(root,True))
            save.assert_called_with(root/"scores",files,True)
            dev["receipts"]["plain"] = "changed"
            with self.assertRaisesRegex(ValueError,"receipt"):
                f.fit(root,True)
            drift = True
            with self.assertRaisesRegex(ValueError,"unpaired"):
                f.fit(root,True)


if __name__=="__main__":
    unittest.main()
