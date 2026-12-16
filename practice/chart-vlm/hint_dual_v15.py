"""Check a single format hint on the 32 other images. Do not alter development scoring."""
import argparse
from pathlib import Path

from build_dual_v15 import catalog, check, encode, lines, load, sha
from probe_ratio_v14 import REFERENCE, REF_SHA
from score_prompt_v10 import read_run
from train_dual_v15 import inputs, development, archive
from wording_dual_v15 import PROMPTS

PAIR = ("original","combined")


def questions(probe):
    cases = []
    for q in probe[::2]:
        names = catalog()[q["source_group"]][2]
        values = q["values"]
        check(values.count(max(values))==1,"ambiguous maximum")
        for version in PAIR:
            c = {k:q[k] for k in ("image_path","image_sha256","series","scene","values","swapped",
                                  "value_labels","chart_type","source_group","tick_step")}
            cases.append(dict(c,case_id=q["case_id"][:-2]+"-"+version,task="highest",answer_type="label",
                              unit=None,expected=names[values.index(max(values))],wording=version,
                              question=PROMPTS[version]))
    check(len(cases)==len({q["case_id"] for q in cases})==64 and
          len({q["image_sha256"] for q in cases})==32,"image coverage")
    return cases


def summarize(rows):
    check(len(rows)==len({r["case_id"] for r in rows})==64,"request coverage")
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        check((a["wording"],b["wording"])==PAIR and all(a[k]==b[k] for k in
              ("series","scene","image_sha256","expected","value_labels","swapped")),"image pairing")
    for i in range(1,9):
        series = [r for r in rows if r["series"]==i]
        check(len(series)==8 and len({r["expected"] for r in series})==1 and
              len({(r["wording"],r["swapped"],r["value_labels"]) for r in series})==8,"series coverage")
    result = {}
    for label,subset in [("all",rows),("axis",[r for r in rows if not r["value_labels"]]),
                         ("labels",[r for r in rows if r["value_labels"]])]:
        part = {}
        for version in PAIR:
            qs = [r for r in subset if r["wording"]==version]
            part[version] = dict(n=len(qs),correct=sum(r["status"]=="correct" for r in qs),
                                 valid=sum(not r["status"].startswith("invalid_") for r in qs),
                                 complete_series=[i for i in range(1,9) if all(
                                     r["status"]=="correct" for r in qs if r["series"]==i)])
        changes = {"kept":[],"gained":[],"lost":[],"missed":[]}
        for a,b in zip(subset[::2],subset[1::2],strict=True):
            idx = 2*(a["status"]=="correct")+(b["status"]=="correct")
            changes[("missed","gained","lost","kept")[idx]].append(a["case_id"])
        result[label] = dict(part,changes=changes)
    return result


def run(root,prepare=False,replay=False):
    dev = development(root,True)
    check(not dev["may_check_transfer"],"outside selection only")
    _,arms,_ = inputs(root,not replay)
    qs = questions(arms["probe"])
    manifest = root/"data/hint.jsonl"
    archive(manifest.parent,{manifest.name:lines(qs)},not prepare)
    if prepare:
        return
    check(sha(REFERENCE)==REF_SHA,"changed reference")
    cases = {q["case_id"]:q for q in qs}
    scores,_,receipt = read_run(root/"hint/dual",cases,load(REFERENCE),dev["adapters"]["dual"],manifest)
    rows = [dict(q,**scores[q["case_id"]]["raw"]) for q in qs]
    groups = summarize(rows)
    summary = dict(scope="Two user prompts on the same diagnostic images. No selection or replacement.",
                   manifest=sha(manifest),development=sha(root/"scores/dev.json"),
                   previous=sha(root/"scores/wording.json"),run=receipt,groups=groups)
    archive(root/"scores",{"hint.json":encode(summary),"hint.jsonl":lines(rows)},replay)
    for key,group in groups.items():
        print(key,group["original"],group["combined"],"lost",len(group["changes"]["lost"]))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare",action="store_true")
    mode.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    run(args.root,args.prepare,args.replay)
