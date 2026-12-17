"""Small in-memory panels. No inference or production score files."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import score_half_v32 as s


def answer(q,m,v,unit=True):
    status = "wrong_unit" if not unit else ("correct" if v==q["expected"] else "wrong_numeric")
    f = dict(status=status,observed=v,unit_correct=unit,observed_unit=q["unit"] if unit else "wrong")
    q["outputs"][m] = dict(raw=f.copy(),formatted=f)


def panel(name,n):
    rows = []
    for i in range(1,n+1):
        step = 10 if i%2 else 20
        for offset,regime in enumerate(s.REGIMES,-1):
            k = f"{name}-{i}-{regime}"
            gap = step//2+offset
            q = dict(scene=i,regime=regime,tick_step=step,case_id=k,image_sha256=k,
                     task="difference",value_labels=False,operands=[30+gap,30],expected=gap,
                     values=[30+gap,30,4,9,70],indices=[0,1],question="甲乙的差值",unit="件",
                     top_tick=step*15,operand_labels=["甲","乙"],chart_type="bar",source_group="test",
                     color="#234567",outputs={})
            for m in s.ARMS:
                answer(q,m,gap)
            rows.append(q)
    return rows


class HalfTest(unittest.TestCase):
    def test_center_regression_and_side_gains_are_separate(self):
        rows = panel("fit",3)
        for q in rows[:3]:
            answer(q,"parent",5)
            answer(q,"plain",5)
        answer(rows[1],"contrast",6)
        report = s.summarize(rows)
        group = report["groups"]
        self.assertEqual(group["non_center"]["comparisons"]["plain_to_contrast"]["gained_ids"],
                         ["fit-1-below","fit-1-above"])
        self.assertEqual(group["half"]["comparisons"]["parent_to_contrast"]["lost_ids"],["fit-1-half"])
        self.assertEqual(group["all"]["comparisons"]["plain_to_contrast"]["net"],1)
        self.assertEqual(report["triplets"]["models"]["contrast"]["all_correct"],2)
        self.assertEqual(report["triplets"]["models"]["contrast"]["both_sides_correct"],3)
        self.assertEqual(report["triplets"]["models"]["parent"]["always_half"],1)
        self.assertEqual(report["triplets"]["comparisons"]["always_half"]["parent_to_contrast"]["lost_ids"],[1])
        self.assertEqual(report["tick_step"]["10"]["all"]["n"],6)

    def test_constant_wrong_wrong_unit_and_order(self):
        rows = panel("probe",2)
        for q in rows[:3]:
            answer(q,"parent",4)
        for q in rows[3:]:
            answer(q,"parent",10,q["regime"]!="half")
        first = s.summarize(rows)
        d = first["triplets"]["models"]["parent"]
        self.assertEqual([d[k] for k in ("all_same","always_half","unusable")],[1,0,1])
        self.assertEqual(first["groups"]["half"]["models"]["parent"]["wrong_unit"],1)
        self.assertEqual(first["scenes"][1]["parent"]["values"],[10,None,10])
        self.assertEqual(first["scenes"],s.summarize(rows[::-1])["scenes"])

    def test_corrupt_triplet(self):
        rows = panel("fit",2)
        for key,value in (("question","other"),("regime","half"),("image_sha256","fit-2-half"),
                          ("expected",7),("values",[34,30,7,9,70]),("value_labels",True)):
            bad = deepcopy(rows)
            bad[0][key] = value
            with self.subTest(k=key), self.assertRaises(ValueError):
                s.summarize(bad)
        with self.assertRaises(ValueError):
            s.summarize(rows[:-1])
        rows[0]["outputs"]["parent"]["formatted"]["observed"] = 1
        with self.assertRaisesRegex(ValueError,"score changed"):
            s.summarize(rows)

    def test_dynamic_svg(self):
        data = dict(panels=dict(fit=s.summarize(panel("fit",2)),probe=s.summarize(panel("probe",5))))
        image = s.svg(data)
        self.assertEqual(s.svg(deepcopy(data)),image)
        text = list(ET.fromstring(image).itertext())
        for value in ("2 组 · 6 题","5 组 · 15 题","恒答半格","5 / 5","2 / 2"):
            self.assertIn(value,text)

    def test_replay_with_different_panel_sizes_and_candidate_veto(self):
        root = Path("synthetic")
        adapters = {"parent":s.load(s.V29)["adapter"]}
        for m,d in zip(s.ARMS[1:],("1","2"),strict=True):
            adapters[m] = {**adapters["parent"],"adapter_model.safetensors":d*64}
        dev = dict(candidate="contrast",adapters=adapters,receipts={"plain":"plain","contrast":"contrast"},
                   may_check_transfer=False)
        trainer = SimpleNamespace(development=Mock(return_value=dev))
        sources,answers,files,meta = [],{}, {},{}
        for (label,name),n in zip(s.PANELS.items(),(2,3),strict=True):
            data = panel(label,n)
            answers[label] = {q["case_id"]:q.pop("outputs") for q in data}
            sources.append(data)
            path = root/"data"/(name+".jsonl")
            files[path] = s.lines(data)
            meta[name] = sha256(files[path]).hexdigest()
        builder = SimpleNamespace(build=Mock(return_value=(*sources,meta)))
        files[root/"data/audit.json"] = s.encode(meta)
        old_read,old_sha,old_load = Path.read_bytes,s.sha,s.load
        def read(path):
            if path==root/"scores/dev.json":
                return s.encode(dev)
            return files[path] if path in files else old_read(path)
        def sha(path):
            if path.name=="train-receipt.json":
                return path.parent.name
            return sha256(read(path)).hexdigest() if root in path.parents else old_sha(path)
        def load(path):
            if path.name=="train-receipt.json":
                m = path.parent.name
                return dict(artifact_sha256=adapters[m],manifest_sha256=meta["manifest"],arm=m,parent=adapters["parent"])
            return old_load(path)
        def cases(path):
            data = sources[int(path.name=="probe.jsonl")]
            return {q["case_id"]:q for q in data}
        drift = False
        def run(path,inputs,ref,adapter,manifest):
            arm,label = path.name,path.parent.name
            self.assertEqual(adapter,adapters[arm])
            self.assertEqual(manifest,root/"data"/(s.PANELS[label]+".jsonl"))
            sizes = dict.fromkeys(inputs,100+int(drift and arm=="contrast"))
            return {k:v[arm] for k,v in answers[label].items()}, sizes, {}
        modules = {"train_half_v32":trainer, "build_half_v32":builder}
        with patch.dict("sys.modules",modules),patch.object(Path,"read_bytes",read), \
                patch.object(s,"read_cases",side_effect=cases),patch.object(s,"read_run",side_effect=run), \
                patch.object(s,"sha",side_effect=sha),patch.object(s,"load",side_effect=load), \
                patch.object(s,"archive") as save:
            result = s.score(root,False)
            trainer.development.assert_called_once_with(root,True)
            files_out = save.call_args.args[1]
            self.assertEqual(set(files_out),{"half.json","half.jsonl","half.svg"})
            self.assertEqual(len(files_out["half.jsonl"].splitlines()),15)
            self.assertNotIn("selected",result)
            self.assertEqual(result,s.score(root,True))
            save.assert_called_with(root/"scores",files_out,True)
            drift = True
            with self.assertRaisesRegex(ValueError,"prompt drift"):
                s.score(root,True)
            dev["candidate"] = "plain"
            with self.assertRaisesRegex(ValueError,"candidate"):
                s.score(root,True)
            dev["candidate"] = "contrast"
            dev["receipts"]["contrast"] = "changed"
            with self.assertRaisesRegex(ValueError,"receipt"):
                s.score(root,True)


if __name__=="__main__":
    unittest.main()
