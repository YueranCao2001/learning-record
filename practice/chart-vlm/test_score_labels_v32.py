"""Synthetic scored answers, independent labels and refusal cases. No GPU or output files."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import unittest
from unittest.mock import patch

import pixel_half_v32 as pixel
import score_labels_v32 as s


def answer(value, unit="件", good=True):
    status = "wrong_unit" if unit!="件" else "correct" if good else "wrong_numeric"
    return dict(formatted=dict(observed=value,observed_unit=unit,unit_correct=unit=="件",status=status))


def fixture():
    cases,annotated,records = {},[],[]
    for i,regime in enumerate(s.half.REGIMES,1):
        uid = "q"+str(i)
        q = dict(case_id=uid,scene=1,tick_step=10,regime=regime,split="diagnostic",expected=3+i,
                 unit="件",question="甲比乙多多少？",values=[33+i,30,14,67,85],indices=[0,1],
                 operands=[33+i,30],image_path=uid+".png",image_sha256=uid,value_labels=False)
        cases[uid] = q
        annotated.append(dict(q,image_path=f"images/annotated-{i:02d}.png",image_sha256=uid+"-new",value_labels=True))
        records.append(dict(case_id=uid,split=q["split"],question=q["question"],image_sha256=uid,
                            status="ok",answer=q["expected"],unit=q["unit"],indices=q["indices"],
                            operands=q["operands"],values=q["values"],label_sha256=uid+"-new"))
    return cases,annotated,records


class LabelTests(unittest.TestCase):
    def setUp(self):
        self.cases,self.annotated,self.records = fixture()
        self.audit = dict(manifest="labelled",declined=[])

    def test_signed_pixel_arithmetic_and_wrong_unit(self):
        ref = self.cases["q1"]
        r = dict(self.records[0],values=[29,30,14,67,85],operands=[29,30],answer=-1)
        self.assertEqual(s.arithmetic(r),-1)
        with self.assertRaisesRegex(ValueError,"arithmetic"):
            s.arithmetic(dict(r,answer=1))
        offset = dict(self.records[0],values=[35,31,14,67,85],operands=[35,31])
        self.assertTrue(s.pixel_result(ref,offset)["cancellation"])
        self.assertFalse(s.pixel_result(ref,dict(offset,unit="个"))["correct"])

    def test_refusal_keeps_entire_denominator(self):
        first = self.records[0]
        self.records[0] = dict(case_id="q1",split="diagnostic",image_sha256="q1",
                               question=first["question"],status="decline",reason="ambiguous")
        audit = dict(manifest=None,declined=["q1"])
        with self.assertRaisesRegex(ValueError,"drop"):
            s.match(self.cases,self.annotated[1:],self.records,audit)
        reads = s.match(self.cases,[],self.records,audit)
        rows = [dict(q,pixel=s.pixel_result(q,reads[k]),annotated_sha256=None,
                     **{m:dict(original=answer(q["expected"])) for m in s.ARMS}) for k,q in self.cases.items()]
        result = s.summarize(rows)
        all_rows = result["groups"]["all"]
        self.assertEqual(all_rows["pixel"]["rate"],2/3)
        self.assertEqual(all_rows["pixel"]["declined"],1)
        self.assertEqual(all_rows["pixel"]["reasons"],{"ambiguous":1})
        self.assertIsNone(all_rows["models"]["contrast"]["labelled"])
        self.assertEqual(result["triplets"]["pixel"]["correct"],0)
        with self.assertRaisesRegex(ValueError,"refusal"):
            s.arithmetic(dict(self.records[0],answer=4))

    def test_refuse_gold_prompt_or_image_leakage(self):
        s.match(self.cases,self.annotated,self.records,self.audit)
        for key,value in (("question","真值 4"),("expected",999),("hint","secret"),("image_path","4.png"),
                          ("image_sha256","q1"),("value_labels",False)):
            panel = deepcopy(self.annotated)
            panel[0][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError):
                s.match(self.cases,panel,self.records,self.audit)
        with self.assertRaises(ValueError):
            s.match(self.cases,self.annotated,self.records[::-1],self.audit)

    def test_per_question_changes_and_pixel_baseline(self):
        rows = []
        for i,q in enumerate(self.cases.values()):
            before = answer(q["expected"]+int(i==0),good=i!=0)
            after = answer(q["expected"],unit="个" if i==1 else "件")
            views = dict(original=before,labelled=after)
            rows.append(dict(q,annotated_sha256="new",pixel=s.pixel_result(q,self.records[i]),
                             contrast=views,parent=views))
        result = s.summarize(rows)
        group = result["groups"]["all"]
        diff = group["comparisons"]["contrast"]
        self.assertEqual((diff["gained_ids"],diff["lost_ids"],diff["net"]),(["q1"],["q2"],0))
        self.assertEqual(group["pixel_to_labelled"]["parent"]["lost_ids"],["q2"])
        self.assertEqual(result["groups"]["non_center"]["comparisons"]["contrast"]["net"],1)
        self.assertEqual(result["groups"]["half"]["comparisons"]["contrast"]["net"],-1)

    def test_replay_compares_same_model_and_rejects_layout_drift(self):
        root = Path("synthetic")
        folder = root/"scores"
        adapters = dict(parent="parent-adapter",plain="other",contrast="contrast-adapter")
        files = {root/"pixel/reads.jsonl":s.lines(self.records),root/"data/probe.jsonl":s.lines(list(self.cases.values())),
                 root/"pixel/data/manifest.jsonl":s.lines(self.annotated),folder/"dev.json":b"dev",
                 folder/"half.json":b"half"}
        old_sha,old_read,old_load = s.sha,Path.read_bytes,s.load
        def digest(path):
            return sha256(files[path]).hexdigest() if path in files else old_sha(path)
        def read(path):
            return files[path] if path in files else old_read(path)
        def load(path):
            return {"candidate":"contrast"} if path==folder/"dev.json" else old_load(path)
        self.audit.update(manifest=digest(root/"pixel/data/manifest.jsonl"),reads=digest(root/"pixel/reads.jsonl"))
        files[root/"pixel/audit.json"] = s.encode(self.audit)
        probe = digest(root/"data/probe.jsonl")
        groups = {k:dict(n=n,models={m:dict(correct=n) for m in s.ARMS}) for k,n in
                  (("all",3),("non_center",2),("below",1),("above",1),("half",1))}
        original = dict(manifests=dict(probe=probe,fit="training"),adapters=adapters,
                        panels=dict(probe=dict(groups=groups)),dev=digest(folder/"dev.json"),
                        runs=dict(probe={m:m for m in s.ARMS}))
        def cases(path):
            return self.cases if path.name=="probe.jsonl" else {q["case_id"]:q for q in self.annotated}
        drift = False
        def run(path,inputs,ref,adapter,manifest):
            name = path.name
            self.assertEqual(adapter,adapters[name])
            self.assertEqual(inputs,cases(manifest))
            layout = dict.fromkeys(inputs,99+int(drift and path.parent.name=="pixel"))
            return {k:answer(q["expected"]) for k,q in inputs.items()},layout,name
        with patch.object(s.half,"score",return_value=original) as baseline, \
                patch.object(s.half,"identities",return_value=adapters),patch.object(s,"PROBE",probe), \
                patch.object(s,"load",side_effect=load),patch.object(s,"read_cases",side_effect=cases), \
                patch.object(pixel,"verify",return_value=(self.annotated,self.records,self.audit)), \
                patch.object(Path,"read_bytes",read),patch.object(s,"sha",side_effect=digest), \
                patch.object(s,"read_run",side_effect=run),patch.object(s,"archive") as save:
            report = s.score(root,False)
            baseline.assert_called_once_with(root,True)
            blobs = save.call_args.args[1]
            self.assertEqual(set(blobs),{"labels.json","labels.jsonl"})
            self.assertEqual(len(blobs["labels.jsonl"].splitlines()),3)
            self.assertEqual(report,s.score(root,True))
            save.assert_called_with(folder,blobs,True)
            drift = True
            with self.assertRaisesRegex(ValueError,"prompt"):
                s.score(root,True)
            original["runs"]["probe"]["parent"] = "replaced"
            with self.assertRaisesRegex(ValueError,"original prediction"):
                s.score(root,True)


if __name__=="__main__":
    unittest.main()
