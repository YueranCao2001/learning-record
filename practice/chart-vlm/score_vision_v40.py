"""Isolate visual projection adaptation from a frozen v35 language adapter."""
import argparse
from pathlib import Path

from train_vision_v40 import verify, REF, SEQ, PLAN, ARM
from score_prompt_v10 import read_run
from score_dev import read_cases
from score_response_v4 import screen, V3
from score_ticks_v38 import observed, correct, exact, summarize
from transfer_layout_v19 import check, archive, encode, lines, load, sha, P, REFERENCE, REF_SHA

MODELS=("parent","sequence",ARM)
ARMS=MODELS[1:]


def development(root,replay):
    run=verify(root,replay)
    plan=load(PLAN)
    previous=load(SEQ/"scores/dev.json")
    settings=load(P/"response-plan-v4.json")
    for name,digest in settings["sources"].items():
        check(sha(P/name)==digest,"original dev settings changed")
    folders=dict(base=V3/"dev/base",parent=REF/"dev/ruler",sequence=SEQ/"dev/sequence",vision=root/"dev/vision")
    adapters=dict(parent=plan["parent"],sequence=previous["adapters"]["sequence"],vision=run["artifact_sha256"])
    report,pairs=screen(folders,adapters,settings)
    for m in ("parent","sequence"):
        check(report["original"]["checks"][m]==previous["original"]["checks"][m],"historical drift")
    report.pop("selected",None)
    report["original"].pop("selected",None)
    checks=report["original"]["checks"]
    protect=report["protection"]
    passed={k:checks[k]["eligible"] and protect[k]["schema"]>=23 and
            protect[k]["highest"]>=protect["base"]["highest"] for k in MODELS}
    report.update(may_check_transfer=passed[ARM],candidate=ARM,plan=sha(PLAN),adapters=adapters,passed=passed,
                  receipts={ARM:sha(root/"train"/ARM/"train-receipt.json")})
    archive(root/"scores",{"dev.json":encode(report),"dev.jsonl":pairs},replay)
    for k in MODELS:
        print("dev",k,checks[k]["rank"],passed[k])
    return report


def evaluate(rows):
    groups={k:[q for q in rows if q["role"]==k] for k in ("inside","tick","diff")}
    check(len(rows)==144 and all(len(g)==48 for g in groups.values()),"missing questions")
    parts={**groups,"mid":[q for q in groups["inside"] if q["offset"]==10],
           "other":[q for q in groups["inside"] if q["offset"]!=10]}
    metrics={k:{m:summarize(g,m) for m in MODELS} for k,g in parts.items()}
    by_scene=[]
    for i in range(1,17):
        view=[q for q in groups["inside"] if q["scene"]==i]
        y=[r["expected"] for r in view]
        check([q["level"] for q in view]==[0,1,2] and y[0]<y[1]<y[2] and
              [q["offset"] for q in view][1]==10 and len({r["floor"] for r in view})==1,"unmatched scene")
        predictions={}
        for m in MODELS:
            x=[observed(q,m) for q in view]
            valid=all(type(a) is int for a in x)
            predictions[m]=dict(answers=x,exact=exact(view,m),increasing=valid and x[0]<x[1]<x[2],
                                correct_span=valid and x[2]-x[0]==y[2]-y[0])
        by_scene.append(dict(scene=i,chart=view[0]["chart_type"],expected=y,models=predictions,
                             delta=predictions["vision"]["exact"]-predictions["parent"]["exact"]))
    totals={m:dict(increasing=sum(q["models"][m]["increasing"] for q in by_scene),
                   span=sum(q["models"][m]["correct_span"] for q in by_scene),
                   complete=sum(q["models"][m]["exact"]==3 for q in by_scene)) for m in MODELS}
    change=sum(q["delta"] for q in by_scene)
    leave=[change-q["delta"] for q in by_scene]
    protected=metrics["tick"]["vision"]["correct"]>=metrics["tick"]["parent"]["correct"]
    return dict(metrics=metrics,scenes=by_scene,sweeps=totals,delta=change,leave_one_out=leave,
                tick_protection=protected,stable=min(leave)>0,passes_diagnostic=protected and min(leave)>0)


def score(root,replay):
    dev=development(root,True)
    folder=root/"diagnostic"
    manifest=folder/"data/manifest.jsonl"
    check(sha(REFERENCE)==REF_SHA and sha(manifest)==load(PLAN)["diagnostic"],
          "diagnostic identity")
    cases=read_cases(manifest)
    answers,runs,layouts={},{},{}
    for arm in MODELS:
        answers[arm],layouts[arm],runs[arm]=read_run(folder/arm,cases,load(REFERENCE),dev["adapters"][arm],manifest)
    check(all(layouts[m]==layouts["parent"] for m in ARMS),"input length mismatch")
    rows=[dict(q,outputs={m:answers[m][k] for m in MODELS}) for k,q in cases.items()]
    result=evaluate(rows)
    result.update(scope="Vision trial vs parent. Sequence is a reference only. No release.",runs=runs,plan=sha(PLAN),
                  program=sha(Path(__file__)),manifest=sha(manifest),dev=sha(root/"scores/dev.json"),
                  dev_pass=dev["passed"]["vision"])
    result["may_design_transfer"]=result["dev_pass"] and result["passes_diagnostic"]
    archive(root/"scores",{"study.json":encode(result),"study.jsonl":lines(rows)},replay)
    for key,g in result["metrics"].items():
        print(key,[g[m]["correct"] for m in MODELS],"of",g["parent"]["n"])
    print("May plan transfer",result["may_design_transfer"])
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--dev",action="store_true")
    args=parser.parse_args()
    (development if args.dev else score)(args.root,args.replay)
