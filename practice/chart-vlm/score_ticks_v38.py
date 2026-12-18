"""Replay the v38 matched experiment. A veto is terminal, no fallback arm."""
import argparse
from pathlib import Path

from probe_ticks_v38 import probes, PIN
from train_ticks_v38 import verify, REF, PLAN, ARMS
from score_prompt_v10 import read_run
from score_dev import read_cases
from score_response_v4 import screen, V3
from transfer_layout_v19 import check, archive, encode, lines, load, sha, P, REFERENCE, REF_SHA

MODELS = ("parent", *ARMS)
DIGEST = "926209546fdd94d805db8d2cb293c8dfe1fdff8fa38cbfce89df72b350bc4628"


def development(root,replay):
    check(sha(PLAN)==PIN, "plan changed")
    plan = load(PLAN)
    training = {arm:verify(root,arm,replay) for arm in ARMS}
    check(training["repeat"]["parameter_sha256_after"]!=training["ticks"]["parameter_sha256_after"],
          "same final parameters")
    adapters = dict(parent=plan["parent"], **{a:r["artifact_sha256"] for a,r in training.items()})
    settings = load(P/"response-plan-v4.json")
    for name,digest in settings["sources"].items():
        check(sha(P/name)==digest,"original dev settings changed")
    folders = dict(base=V3/"dev/base",parent=REF/"dev/ruler",**{a:root/"dev"/a for a in ARMS})
    report, pairs = screen(folders,adapters,settings)
    check(report["original"]["checks"]["parent"]==load(REF/"scores/dev.json")["original"]["checks"]["ruler"],
          "parent scores drift")
    report.pop("selected",None)
    report["original"].pop("selected",None)
    # No choosing among the three scores. The experimental arm was fixed in advance.
    checks = report["original"]["checks"]
    protect = report["protection"]
    allowed = {k:checks[k]["eligible"] and protect[k]["schema"]>=23 and
                   protect[k]["highest"]>=protect["base"]["highest"] for k in MODELS}
    report.update(candidate="ticks",plan=PIN,adapters=adapters,passed=allowed,
                  receipts={a:sha(root/"train"/a/"train-receipt.json") for a in ARMS})
    archive(root/"scores",{"dev.json":encode(report),"dev.jsonl":pairs},replay)
    for k in MODELS:
        print("dev",k,checks[k]["rank"],allowed[k])
    return report


def observed(row,model):
    return row["outputs"][model]["formatted"]["observed"]


def correct(row,model):
    return row["outputs"][model]["formatted"]["status"]=="correct"


def exact(rows,model):
    return sum(correct(r,model) for r in rows)


def summarize(rows,model):
    errors = [abs(observed(q,model)-q["expected"]) for q in rows if type(observed(q,model)) is int]
    return dict(n=len(rows),correct=exact(rows,model),numeric=len(errors),sum_abs=sum(errors),
                within_one=sum(a<=1 for a in errors),mae=sum(errors)/len(errors) if errors else None,
                wrong_unit=sum(not q["outputs"][model]["formatted"]["unit_correct"] for q in rows))


def changes(rows):
    effects = {q["scene"]:int(correct(q,"ticks"))-int(correct(q,"repeat")) for q in rows}
    check(set(effects)==set(range(1,17)) and len(rows)==16,"missing scene")
    delta = sum(effects.values())
    return dict(delta=delta, gained=[i for i,d in effects.items() if d>0],
                lost=[i for i,d in effects.items() if d<0],leave_one_out={str(i):delta-d for i,d in effects.items()})


def primary(rows):
    by_stratum = {}
    for key in ("tick","inside","mixed"):
        part = [q for q in rows if q["position"]==key]
        by_stratum[key] = {m:summarize(part,m) for m in MODELS}
        by_stratum[key]["paired"] = changes(part)
    stable = min(by_stratum["inside"]["paired"]["leave_one_out"].values())>0
    protected = by_stratum["tick"]["paired"]["delta"]>=0
    return dict(strata=by_stratum,stable_inside=stable,no_tick_loss=protected,
                passes_diagnostic=stable and protected)

def parts(rows,seen):
    sample = rows[80:] if seen else rows[:80]
    direct = [q for q in sample if q["role"]=="direct" or (not seen and q["position"]=="inside" and q["role"] in ("high","low"))]
    grouped = {q["case_id"]:{"direct":q} for q in direct}
    for r in sample:
        if r["role"] in ("lower","offset"):
            target = grouped[r["reference"]]
            check(r["role"] not in target and r["image_sha256"]==target["direct"]["image_sha256"],"ambiguous pair")
            target[r["role"]] = r
    check(len(grouped)==(24 if seen else 16),"incomplete probes")
    table = []
    for key,group in grouped.items():
        point,lo,off = [group[k] for k in ("direct","lower","offset")]
        check(point["expected"]==lo["expected"]+off["expected"] and lo["expected"]%20==0
              and 0<off["expected"]<20 and point["tick_step"]==20,"bad reference")
        results = {}
        for m in MODELS:
            a,b = observed(lo,m),observed(off,m)
            valid = (type(a) is int and type(b) is int and 0<=a<(160 if seen else 240)
                     and a%20==0 and 0<b<20 and all(r["outputs"][m]["formatted"]["unit_correct"] for r in (lo,off)))
            results[m] = dict(direct=correct(point,m), lower=correct(lo,m), offset=correct(off,m),
                              valid_parts=valid, both=correct(lo,m) and correct(off,m),
                              combined=(a+b if valid else None))
        table.append(dict(reference=key,expected=point["expected"],models=results))
    return dict(n=len(table),metrics={m:{k:sum(r["models"][m][k] for r in table)
                for k in ("direct","lower","offset","valid_parts","both")} for m in MODELS},cases=table)


def triads(rows):
    summary = {}
    for model in MODELS:
        both,all_three,consistent,subtracted = [],[],[],[]
        for high,low,diff in zip(rows[::3],rows[1::3],rows[2::3],strict=True):
            n = high["scene"]
            check(n==low["scene"]==diff["scene"] and high["expected"]-low["expected"]==diff["expected"]
                  and [r["role"] for r in (high,low,diff)]==["high","low","diff"],"triad mismatch")
            a,b,c = (observed(q,model) for q in (high,low,diff))
            if correct(high,model) and correct(low,model):
                both.append(n)
                if correct(diff,model):
                    all_three.append(n)
            if type(a) is int and type(b) is int:
                if a-b==c:
                    consistent.append(n)
                if a-b==diff["expected"]:
                    subtracted.append(n)
        summary[model] = dict(both=both,all_three=all_three,consistent=consistent,subtracted=subtracted)
    return summary


def score(root,replay):
    dev = development(root,True)
    probes(root,True)
    folder = root/"diagnostic"
    manifest = folder/"data/combined.jsonl"
    check(sha(manifest)==DIGEST and sha(REFERENCE)==REF_SHA,"diagnostic changed")
    cases = read_cases(manifest)
    answers,runs,layouts = {},{},{}
    for m in MODELS:
        answers[m],layouts[m],runs[m] = read_run(folder/m,cases,load(REFERENCE),dev["adapters"][m],manifest)
    check(all(layouts[k]==layouts["parent"] for k in ARMS),"prompt lengths differ")
    rows = [dict(q,outputs={m:answers[m][key] for m in MODELS}) for key,q in cases.items()]
    result = primary(rows[:48])
    result.update(scope="v38 A/B diagnostic only. No release approval.",plan=PIN,manifest=DIGEST,runs=runs,
                  program=sha(Path(__file__)),dev=sha(root/"scores/dev.json"),triads=triads(rows[:48]),
                  seen=parts(rows,True),new=parts(rows,False),dev_pass=dev["passed"]["ticks"])
    result["may_design_transfer"] = result["dev_pass"] and result["passes_diagnostic"]
    archive(root/"scores",{"study.json":encode(result),"study.jsonl":lines(rows)},replay)
    for k,r in result["strata"].items():
        print(k,[r[m]["correct"] for m in MODELS], "of 16")
    print("May plan transfer",result["may_design_transfer"])
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--dev",action="store_true")
    args=parser.parse_args()
    (development if args.dev else score)(args.root,args.replay)
