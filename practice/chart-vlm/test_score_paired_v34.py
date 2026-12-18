"""CPU-only synthetic checks for paired diagnostics, including six in-memory generation runs."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

from build_paired_v34 import panel
import score_paired_v34 as s
from score_transfer_v6 import parse


def reply(q, arm, number, unit=None):
    text = json.dumps(dict(answer=number,unit=q["unit"] if unit is None else unit))
    q.setdefault("outputs",{})[arm] = parse({"q":q},{"q":{"output":text}})["q"]


def fixture(label="probe"):
    if label=="probe":
        rows = panel("diagnostic",1,"v3-shift",20,"half",[180,170,90,15,199],0,1)
    else:
        rows = panel("train",1,"v3-bags",10,"short",[64,61,22,53,77],0,1)
    for q in rows:
        q.update(panel=label,image_sha256=q["image_id"])
        for m in s.ARMS:
            reply(q,m,q["expected"])
    return rows


class PairedScoreTest(unittest.TestCase):
    def test_matched_denominator_and_flips(self):
        rows = fixture()
        reply(rows[0],"parent",11)
        reply(rows[3],"joint",9)
        reply(rows[1],"joint",181)
        data,images = s.summarize(rows)
        self.assertEqual(len(images),2)
        self.assertEqual(images[0]["outputs"]["joint"]["manual"],11)
        self.assertTrue(images[0]["outputs"]["joint"]["direct_only"])
        group = data["groups"]["all"]
        parent,joint = (group["models"][m] for m in ("parent","joint"))
        self.assertEqual((parent["flips_same_reads"],joint["flips_changed_reads"]),(1,1))
        self.assertEqual((parent["wrong_given_reads"],joint["wrong_given_reads"]),(.5,1.0))
        moves = group["comparisons"]["parent_to_joint"]
        self.assertEqual(moves["direct_correct"]["net"],0)
        self.assertEqual(moves["direct_correct"]["gained_ids"],[rows[0]["case_id"]])
        self.assertEqual(moves["read_correct"]["lost_ids"],[rows[1]["case_id"]])
        self.assertEqual(moves["direct_common_reads"]["n"],1)
        self.assertEqual(moves["direct_common_reads"]["net"],-1)
        self.assertEqual(group["common_reads"]["direct_correct"],dict(parent=1,direct=1,joint=0))
        self.assertEqual(group["common_reads"]["ids"],[rows[3]["case_id"]])
        self.assertEqual(moves["wrong_despite_reads"]["absent_by_lost_reads"],[rows[0]["case_id"]])
        self.assertEqual(group["comparisons"]["direct_to_joint"]["both_correct"]["lost_ids"],[1])
        self.assertEqual(data["groups"]["half"]["images"],2)
        self.assertEqual(data["tick_step"]["10"]["n"],0)

    def test_wrong_values_and_cancellation(self):
        rows = fixture()
        for i in (0,3):
            reply(rows[i],"joint",11)
            reply(rows[i+1],"joint",181)
            reply(rows[i+2],"joint",171)
            reply(rows[i],"direct",12+i)
        reply(rows[1],"parent",179)
        reply(rows[0],"parent",9)
        result,images = s.summarize(rows)
        models = result["groups"]["all"]["models"]
        self.assertEqual(models["joint"]["stable_wrong"],1)
        self.assertEqual(models["joint"]["same_direct"],1)
        self.assertEqual(models["joint"]["cancellation"],2)
        self.assertEqual(models["joint"]["manual_only"],2)
        self.assertIsNone(models["joint"]["wrong_given_reads"])
        self.assertEqual(models["joint"]["both_reads"],0)
        self.assertEqual(models["direct"]["changed_wrong"],1)
        self.assertEqual(models["parent"]["consistent_wrong"],1)
        self.assertEqual(images[1]["outputs"]["joint"]["residual"],1)
        self.assertTrue(images[0]["outputs"]["parent"]["consistent_wrong"])

    def test_invalid_and_units_stay_in_denominator(self):
        rows = fixture()
        reply(rows[0],"joint",10,"wrong unit")
        reply(rows[3],"joint",None)
        reply(rows[4],"joint",True)
        result,images = s.summarize(rows)
        j = result["groups"]["all"]["models"]["joint"]
        self.assertEqual((j["direct_correct"],j["images"],j["unusable_wrong"]),(0,2,1))
        self.assertEqual(j["usable_colour_pairs"],0)
        self.assertEqual((j["invalid"],j["wrong_unit"],j["read_questions"]),(3,1,4))
        self.assertEqual((j["wrong_despite_reads"],j["wrong_given_reads"]),(1,1.0))
        self.assertIsNone(images[0]["outputs"]["joint"]["values"]["diff"])
        self.assertIsNone(images[1]["outputs"]["joint"]["manual"])

    def test_reject_mixed_cases_truth_and_palette(self):
        rows = fixture()
        for i,k,v in ((0,"scene",3),(1,"point",1),(0,"indices",[-1,1]),(4,"question","changed"),
                      (3,"color",rows[0]["color"]),(1,"role","low"),(1,"expected",181),
                      (3,"case_id",rows[0]["case_id"]),(2,"image_id","other"),(5,"value_labels",True)):
            with self.subTest(key=k),self.assertRaises(ValueError):
                bad = deepcopy(rows)
                bad[i][k] = v
                s.summarize(bad)
        with self.assertRaises(ValueError):
            s.summarize(rows[:-1])
        rows[0]["outputs"]["parent"]["formatted"]["status"] = "wrong_numeric"
        with self.assertRaisesRegex(ValueError,"strict"):
            s.summarize(rows)

    def test_exclusion_and_svg(self):
        train,probe = fixture("fit"),fixture()
        s.disjoint(train,probe)
        report = dict(panels={name:s.summarize(fixture(name))[0] for name in s.PANELS})
        data = s.svg(report)
        self.assertEqual(data,s.svg(deepcopy(report)))
        self.assertIn("180 − 170 = 10",list(ET.fromstring(data).itertext()))
        probe[0]["values"][2:4] = [61,64]
        with self.assertRaisesRegex(ValueError,"co-occurs"):
            s.disjoint(train,probe)
        with self.assertRaisesRegex(ValueError,"reuse"):
            s.disjoint(train,train)

    def test_archive_binding_and_replay(self):
        root = Path("synthetic")
        original = Path.read_bytes
        memory,sources,meta = {},[],{}
        def read(path):
            return memory[path] if path in memory else original(path)
        adapters = {"parent":s.load(s.PARENT)["adapter"]}
        for arm,digit in zip(s.ARMS[1:],"12",strict=True):
            adapters[arm] = {**adapters["parent"],"adapter_model.safetensors":digit*64}
        with patch.object(Path,"read_bytes",read), \
                patch.object(Path,"read_text",lambda path,encoding:read(path).decode(encoding)):
            for label,(name,_) in s.PANELS.items():
                rows = fixture(label)
                for q in rows:
                    q.pop("outputs")
                    q.pop("panel")
                sources.append(rows)
                path = root/"data"/(name+".jsonl")
                memory[path] = s.lines(rows)
                meta[name] = s.sha(path)
                for m in s.ARMS:
                    run = root/label/m
                    predictions = [dict(case_id=q["case_id"],image_grid_thw=[1,30,48],input_tokens=56,
                                        generated_tokens=9,output=json.dumps(dict(answer=q["expected"],unit=q["unit"])))
                                   for q in rows]
                    memory[run/"predictions.jsonl"] = s.lines(predictions)
                    memory[run/"run-receipt.json"] = s.encode(dict(s.load(s.REFERENCE),manifest_sha256=meta[name],
                                                               adapter_sha256=adapters[m],cases=len(rows)))
            memory[root/"data/audit.json"] = s.encode(meta)
            plan = dict(meta,audit=s.sha(root/"data/audit.json"),arms=list(s.ARMS[1:]),candidate="joint",
                        parent=adapters["parent"])
            memory[s.PLAN] = s.encode(plan)
            dev = dict(candidate="joint",adapters=adapters,plan=s.sha(s.PLAN),receipts={},may_check_transfer=False)
            for m in s.ARMS[1:]:
                path = root/"train"/m/"train-receipt.json"
                memory[path] = s.encode(dict(arm=m,parent=adapters["parent"],artifact_sha256=adapters[m],
                     manifest_sha256=meta["manifest"],plan=dev["plan"],steps=96,training_cases=64 if m=="direct" else 192))
                dev["receipts"][m] = s.sha(path)
            memory[root/"scores/dev.json"] = s.encode(dev)
            with patch("build_paired_v34.build",return_value=(*sources,meta)), \
                    patch("train_paired_v34.development",return_value=dev) as development, \
                    patch.object(s,"archive") as save:
                result = s.score(root,False)
                development.assert_called_once_with(root,True)
                self.assertNotIn("selected",result)
                blobs = save.call_args.args[1]
                self.assertEqual(set(blobs),{"paired.json","paired.svg","paired.jsonl"})
                self.assertEqual(len(blobs["paired.jsonl"].splitlines()),4)
                self.assertEqual(result,s.score(root,True))
                save.assert_called_with(root/"scores",blobs,True)
                path = root/"probe/joint/predictions.jsonl"
                memory[path] = s.lines([dict(q,input_tokens=57) for q in predictions])
                with self.assertRaisesRegex(ValueError,"prompt"):
                    s.score(root,True)
                memory[root/"probe/joint/run-receipt.json"] = memory[root/"probe/parent/run-receipt.json"]
                with self.assertRaisesRegex(ValueError,"wrong model"):
                    s.score(root,True)
                dev["candidate"] = "direct"
                memory[root/"scores/dev.json"] = s.encode(dev)
                with self.assertRaisesRegex(ValueError,"candidate"):
                    s.score(root,True)


if __name__=="__main__":
    unittest.main()
