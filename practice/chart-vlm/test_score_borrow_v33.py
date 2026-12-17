"""Synthetic CPU-only checks for v33. No real inference, scoring or image generation."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import score_borrow_v33 as s


def answer(q, arm, value, good_unit=True):
    status = "wrong_unit" if not good_unit else "correct" if value==q["expected"] else "wrong_numeric"
    item = dict(status=status, observed=value, observed_unit="件" if good_unit else "个",unit_correct=good_unit)
    q["outputs"][arm] = dict(raw=item.copy(),formatted=item)


def fixture(panel):
    shift = 100 if panel=="probe" else 0
    rows = []
    for n,(high,low,borrow) in enumerate(((26,22,[]),(32,25,[1]),(56,23,[]),(52,39,[1]))):
        key = f"{panel}-{n}"
        q = dict(case_id=key, scene=1, image_sha256=key, split=s.PANELS[panel][1],
                 indices=[0,1],operand_labels=["甲","乙"], operands=[high+shift,low+shift],
                 values=[high+shift,low+shift,2,5,78], expected=high-low, digits=1 if n<2 else 2,
                 borrow=bool(borrow), borrow_columns=borrow, unit="件", question="甲比乙多几件？",
                 task="difference", value_labels=True, tick_step=20 if shift else 10,
                 color="blue", source_group="test", chart_type="line" if shift else "bar", outputs={})
        for m in s.ARMS:
            answer(q,m,q["expected"])
        rows.append(q)
    return rows


class BorrowTest(unittest.TestCase):
    def test_borrow_cascades_and_prefix_oracle(self):
        self.assertEqual(s.borrow_columns(105,98),[1,10])
        self.assertEqual(s.borrow_columns(105,91),[10])
        self.assertEqual(s.borrow_columns(1000,1),[1,10,100])
        self.assertEqual(s.borrow_columns(147,125),[])
        # At each place a loan occurs iff the low-order prefix is insufficient.
        for a in range(1,401):
            for b in range(max(0,a-99),a):
                want = [p for p in (1,10,100) if a%(10*p)<b%(10*p)]
                self.assertEqual(s.borrow_columns(a,b),want)
        for bad in ((True,0),(10,-1),(3,4)):
            with self.assertRaises(ValueError):
                s.borrow_columns(*bad)

    def test_validate_cross_hundred_fields(self):
        q = fixture("probe")[1]
        q.update(operands=[105,98],values=[105,98,2,5,78],borrow_columns=[1,10])
        self.assertEqual(s.cell(q),"one_borrow")
        q.update(operands=[105,91],values=[105,91,2,5,78],digits=2,expected=14,borrow_columns=[10])
        self.assertEqual(s.cell(q),"two_borrow")
        for key,value in (("borrow_columns",[]),("borrow",False),("borrow",1),("digits",1),
                          ("tick_step",5),("chart_type","pie"),("value_labels",False),("expected",13)):
            with self.subTest(k=key), self.assertRaises(ValueError):
                s.cell(dict(q,**{key:value}))

    def test_paired_changes_and_wrong_unit(self):
        rows = fixture("probe")
        answer(rows[0],"plain",rows[0]["operands"][1])
        answer(rows[1],"equation",7,False)
        report,scored = s.summarize(rows)
        overview = report["groups"]["all"]
        diff = overview["comparisons"]["plain_to_equation"]
        self.assertEqual((diff["net"],diff["gained_ids"],diff["lost_ids"]),(0,["probe-0"],["probe-1"]))
        self.assertEqual(overview["models"]["plain"]["matches_operand"],1)
        self.assertEqual(overview["models"]["plain"]["width_mismatch"],1)
        self.assertEqual(overview["models"]["equation"]["wrong_unit"],1)
        self.assertIsNone(scored[1]["strict"]["equation"]["value"])
        self.assertEqual(report["quartets"]["comparisons"]["parent_to_equation"]["lost_ids"],[1])
        self.assertEqual(report["chart_type"]["bar"]["n"],0)
        self.assertEqual(report["tick_step"]["20"]["n"],4)
        self.assertEqual(report["borrow"]["true"]["n"],2)

    def test_reject_changed_quartet_and_output(self):
        rows = fixture("fit")
        for key,value in (("question","different"),("scene",2),("case_id","fit-1"),("source_group","other")):
            changed = deepcopy(rows)
            changed[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                s.summarize(changed)
        with self.assertRaises(ValueError):
            s.summarize(rows[:-1])
        rows[0]["outputs"]["parent"]["formatted"]["status"] = "wrong_numeric"
        with self.assertRaisesRegex(ValueError,"strict"):
            s.summarize(rows)

    def test_deterministic_svg(self):
        data = dict(panels={m:s.summarize(fixture(m))[0] for m in s.PANELS})
        blob = s.svg(data)
        self.assertEqual(blob,s.svg(deepcopy(data)))
        labels = list(ET.fromstring(blob).itertext())
        self.assertIn("一位数 · 需要借位",labels)
        self.assertIn("两位数 · 无需借位",labels)
        data["panels"]["probe"]["groups"]["one_borrow"]["comparisons"]["plain_to_equation"]["lost"] += 1
        with self.assertRaisesRegex(ValueError,"gain"):
            s.svg(data)

    def test_replay_requires_actual_candidate_and_matched_runs(self):
        root = Path("synthetic")
        adapters = {"parent":s.load(s.PARENT)["adapter"]}
        for arm,digit in zip(s.ARMS[1:],("1","2"),strict=True):
            adapters[arm] = {**adapters["parent"],"adapter_model.safetensors":digit*64}
        dev = dict(candidate="equation",adapters=adapters,receipts={"plain":"plain","equation":"equation"},
                   may_check_transfer=False)
        trainer = SimpleNamespace(development=Mock(return_value=dev))
        sources,answers,files,meta = [],{}, {},{}
        for label,(name,_) in s.PANELS.items():
            rows = fixture(label)
            answers[label] = {q["case_id"]:q.pop("outputs") for q in rows}
            sources.append(rows)
            path = root/"data"/(name+".jsonl")
            files[path] = s.lines(rows)
            meta[name] = sha256(files[path]).hexdigest()
        builder = SimpleNamespace(build=Mock(return_value=(*sources,meta)))
        files[root/"data/audit.json"] = s.encode(meta)
        old_read,old_sha,old_load = Path.read_bytes,s.sha,s.load
        def read(path):
            if path==root/"scores/dev.json":
                return s.encode(dev)
            return files[path] if path in files else old_read(path)
        def digest(path):
            if path.name=="train-receipt.json":
                return path.parent.name
            return sha256(read(path)).hexdigest() if root in path.parents else old_sha(path)
        def load(path):
            if path.name=="train-receipt.json":
                m = path.parent.name
                return dict(artifact_sha256=adapters[m],manifest_sha256=meta["manifest"],arm=m,parent=adapters["parent"])
            return old_load(path)
        def cases(path):
            return {q["case_id"]:q for q in sources[int(path.name=="probe.jsonl")]}
        drift = False
        def run(path,inputs,ref,adapter,manifest):
            arm,label = path.name,path.parent.name
            self.assertEqual(adapter,adapters[arm])
            self.assertEqual(manifest,root/"data"/(s.PANELS[label][0]+".jsonl"))
            sizes = dict.fromkeys(inputs,55+int(drift and arm=="equation"))
            return {k:v[arm] for k,v in answers[label].items()}, sizes, {}
        modules = {"train_borrow_v33":trainer, "build_borrow_v33":builder}
        with patch.dict("sys.modules",modules), patch.object(Path,"read_bytes",read), \
                patch.object(s,"read_cases",side_effect=cases), patch.object(s,"read_run",side_effect=run), \
                patch.object(s,"sha",side_effect=digest), patch.object(s,"load",side_effect=load), \
                patch.object(s,"archive") as save:
            result = s.score(root,False)
            trainer.development.assert_called_once_with(root,True)
            blobs = save.call_args.args[1]
            self.assertEqual(set(blobs),{"borrow.json","borrow.jsonl","borrow.svg"})
            self.assertEqual(len(blobs["borrow.jsonl"].splitlines()),8)
            self.assertNotIn("selected",result)
            self.assertEqual(result,s.score(root,True))
            save.assert_called_with(root/"scores",blobs,True)
            drift = True
            with self.assertRaisesRegex(ValueError,"prompt"):
                s.score(root,True)
            dev["candidate"] = "plain"
            with self.assertRaisesRegex(ValueError,"candidate"):
                s.score(root,True)
            dev["candidate"] = "equation"
            dev["receipts"]["plain"] = "changed"
            with self.assertRaisesRegex(ValueError,"receipt"):
                s.score(root,True)


if __name__=="__main__":
    unittest.main()
