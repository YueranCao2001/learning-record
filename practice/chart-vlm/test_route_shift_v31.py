"""Synthetic route checks. No call to a model or service."""
from dataclasses import replace
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import route_shift_v31 as r


def text(n, unit="个"):
    return json.dumps({"answer":n,"unit":unit}, ensure_ascii=False)


Q = r.Request("chart","a"*64,"请算出「腰包」比「帆布包」多出的数量，单位为个。")
A = replace(Q,question="请读取图中「腰包」这一项的数值，单位为个。")
B = replace(Q,question="请读取图中「帆布包」这一项的数值，单位为个。")


def sample():
    # Deliberately unrelated IDs with misleading metadata. Only literal questions can join.
    cases = {k:dict(vars(req),case_id=k,role="low",operands=[777,0],indices=[9,9],
                    unit="个",expected=3 if req==Q else 777,answer_type="integer",
                    task="difference" if req==Q else "read")
             for k,req in [("target",Q),("high",B),("x",A)]}
    predictions = {k:dict(output=text(val),input_tokens=10,generated_tokens=3)
                   for k,val in [("x",10),("target",777),("high",7)]}
    scores = {"target":{m:dict(status="wrong_numeric") for m in r.MODES}}
    return cases,predictions,scores


class RouteTests(unittest.TestCase):
    def test_exact_prompt_only(self):
        self.assertEqual(r.split(Q),((A,B),"个"))
        bad = (Q.question+" ",Q.question+"\n",Q.question*2,Q.question.replace("腰包","帆布包"),
               Q.question.replace("腰包","腰包」和「背包"),Q.question.replace("，",","),
               Q.question.replace("腰包",""),Q.question.replace("腰包","腰 包"),
               Q.question.replace("个。","个或盒。"),Q.question.replace("「",""),A.question,None)
        for prompt in bad:
            with self.subTest(prompt=prompt),self.assertRaises(r.Refused):
                r.split(replace(Q,question=prompt))
        for req in (replace(Q,image_id=""),replace(Q,image_sha256="unknown")):
            with self.assertRaises(r.Refused):
                r.split(req)

    def test_signed_order_and_zero(self):
        for x,y in ((9,2),(2,9),(5,5)):
            for mode in r.MODES:
                answer = r.subtract(Q,[(B,text(y)),(A,text(x))],mode)
                self.assertEqual(answer,{"answer":x-y,"unit":"个"})

    def test_wrong_image_or_ambiguous_read(self):
        for rogue in (replace(B,image_id="other"),replace(B,image_sha256="b"*64),
                      replace(B,question=B.question+" "),A):
            with self.assertRaises(r.Refused):
                r.subtract(Q,[(A,text(10)),(rogue,text(7))],"raw")
        with self.assertRaises(r.Refused):
            r.subtract(Q,[(A,text(10))],"raw")
        with self.assertRaisesRegex(r.Refused,"ambiguous"):
            r.match_reads(Q,{A:["a","duplicate"],B:["b"]})

    def test_bad_json_and_unit_mismatch(self):
        bad = (text(True),text(None),text(7.0),text("7个"),text(7,"件"),
               text(7,None),text(7,"个 "),text(7)+" extra",None,
               '{"answer":7,"answer":8,"unit":"个"}','{"answer":NaN,"unit":"个"}',
               '{"answer":7,"unit":"个","raw":7}',"[7]",'{"answer":7}')
        for mode in r.MODES:
            for raw in bad:
                with self.subTest(mode=mode,raw=raw), self.assertRaises(r.Refused):
                    r.subtract(Q,[(A,raw),(B,text(3))],mode)
            with self.assertRaisesRegex(r.Refused,"wrong_unit"):
                r.subtract(Q,[(A,text(7,"件")),(B,text(2,"件"))],mode)

    def test_raw_formatting_and_cost(self):
        cases,pred,scores = sample()
        pred["x"]["output"] = "```json\n"+text("10")+"\n```"
        stats,rows = r.evaluate(cases,pred,scores)
        self.assertEqual(stats["matched"],1)
        self.assertEqual((stats["raw"]["correct"],stats["raw"]["refused"]),(0,1))
        self.assertEqual(stats["formatted"]["strict_rate"],1)
        self.assertEqual(stats["format_effect"],dict(newly_accepted=1,gained=1,lost=0))
        self.assertEqual(rows["target"]["reads"],["x","high"])
        self.assertEqual(stats["cost"]["direct"]["calls"],1)
        self.assertEqual(stats["cost"]["uncached_reads"],dict(calls=2,input_tokens=20,generated_tokens=6))

    def test_no_reference_or_direct_answer_in_router(self):
        cases,pred,scores = sample()
        stats,before = r.evaluate(cases,pred,scores)
        self.assertEqual(stats["raw"]["correct"],1)
        pred["target"]["output"] = text(5)
        cases["target"].update(expected=5,operands=[20,15],read_ids=["high","x"])
        scores["target"]["raw"]["status"] = "correct"
        with patch.object(r,"route",wraps=r.route) as fn:
            stats,after = r.evaluate(cases,pred,scores)
        requests,_,responses = fn.call_args.args
        self.assertEqual(requests,{"target":Q,"high":B,"x":A})
        self.assertEqual(responses,{"x":text(10),"high":text(7)})
        self.assertEqual(before["target"]["raw"]["output"],after["target"]["raw"]["output"])
        self.assertEqual(stats["raw"]["lost"],1)

    def test_ambiguous_missing_and_unsupported_keep_denominator(self):
        for reason in ("ambiguous_read","missing_read","unsupported_question"):
            cases,pred,scores = sample()
            if reason=="ambiguous_read":
                cases["dup"],pred["dup"] = cases["x"],pred["x"]
            elif reason=="missing_read":
                cases["x"]["image_id"] = "other"
            else:
                cases["target"]["question"] = "某项如何？"
            stats,_ = r.evaluate(cases,pred,scores)
            for mode in r.MODES:
                self.assertEqual(stats[mode]["reasons"],{reason:1})
                self.assertEqual(stats[mode]["n"],1)
                self.assertEqual(stats[mode]["strict_rate"],0)

    def test_multiple_comparisons_reuse_same_requests(self):
        cases,pred,scores = sample()
        cases["back"] = dict(cases["target"],question="请算出「帆布包」比「腰包」多出的数量，单位为个。")
        pred["back"],scores["back"] = pred["target"],scores["target"]
        stats,rows = r.evaluate(cases,pred,scores)
        self.assertEqual(stats["cost"]["uncached_reads"]["calls"],4)
        self.assertEqual(stats["cost"]["unique_reads"]["calls"],2)
        self.assertEqual(rows["back"]["raw"]["output"]["answer"],-3)

    def test_benchmark_rejects_invalid_counts(self):
        with patch.object(r,"read_cases",return_value=sample()[0]),patch.object(r,"read_run") as read, \
                self.assertRaisesRegex(ValueError,"unexpected panel"):
            r.benchmark("v31",Path("."),{}, {})
        read.assert_not_called()

    def test_benchmark_checks_model_paths_and_duplicate_images(self):
        cases,pred = {},{}
        for n in range(96):
            trial,answers,_ = sample()
            for k,q in trial.items():
                key = f"{k}-{n}"
                cases[key] = dict(q,case_id=key,image_id=str(n),image_sha256=f"{n:064x}")
                pred[key] = answers[k]
        manifest = Path("data/manifest.jsonl")
        folders = {m:Path("runs")/m for m in ("base","parent","margin")}
        adapters = dict(base=None,parent={"hash":"A"},margin={"hash":"B"})
        def runner(folder,records,reference,adapter,path):
            self.assertEqual(adapter,adapters[folder.name])
            self.assertEqual(path,manifest)
            self.assertIs(records,cases)
            scored = {k:{m:dict(status="wrong_numeric") for m in r.MODES} for k in records}
            return scored, dict.fromkeys(records,10), dict(predictions="hash")
        def read(path):
            return cases if path==manifest else pred
        with patch.object(r,"read_run",side_effect=runner) as run,patch.object(r,"load",return_value={}), \
                patch.object(r,"sha",return_value="hash"),patch.object(r,"read_cases",side_effect=read):
            result,rows = r.benchmark("v31",manifest,folders,adapters)
            self.assertEqual(run.call_count,3)
            self.assertEqual(len(rows),96)
            self.assertEqual(result["arms"]["margin"]["raw"]["correct"],96)
            self.assertEqual(result["arms"]["base"]["cost"]["unique_reads"]["calls"],192)
            cases["x-0"]["image_sha256"] = cases["x-1"]["image_sha256"]
            with self.assertRaisesRegex(ValueError,"identity"):
                r.benchmark("v31",manifest,folders,adapters)


if __name__=="__main__":
    unittest.main()
