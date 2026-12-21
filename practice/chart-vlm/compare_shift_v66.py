"""Replay a matched diagnostic on the old v53 scenes, never used for model selection."""
from contextlib import redirect_stdout
from io import StringIO
import json

from score_binding_v55 import DAY, check, load, read
from text_scale_v53 import score


CURRENT = DAY/"shift-v66"
START = DAY/"repair-v65"
FIXTURE = DAY/"scale-v53/data"
VIEWS = ("coarse","dense")


def probe(folder, weights):
    receipt = load(weights/"train/s032/train-receipt.json")
    check(receipt["steps"]==32, "diagnostic requires the terminal weights")
    runs = {}
    for name in ("images","text"):
        root = folder/name
        run = load(root/"run-receipt.json")
        check(run["adapter_sha256"]==receipt["artifact_sha256"], "wrong diagnostic adapter")
        check(all(run[k]==receipt[k] for k in ("model_id","revision","weight_sha256")), "wrong base")
        rows = read(root/"predictions.jsonl")
        keys = ("runner_sha256","manifest_sha256","model_config","software","generation")
        runs[name] = ([run[k] for k in keys],
                      [(r["case_id"],r["input_tokens"],r["image_grid_thw"]) for r in rows])
    with redirect_stdout(StringIO()):
        score(FIXTURE/"text.jsonl",folder/"text",folder/"images",True)
    return runs,read(folder/"text/study.jsonl")


def valid(q):
    return q["formatted"]["status"]=="correct"


def observed(q):
    return q["formatted"]["observed"]


def summarize(items):
    out = dict(text=sum(valid(x["text"]) for x in items))
    for k in VIEWS:
        v = [q[k] for q in items]
        errors = []
        for item,r in zip(items,v,strict=True):
            for name,expected in zip(("high","low"),item["operands"],strict=True):
                value = observed(r[name])
                check(type(value) is int,"non-integer read")
                errors.append(value-expected)
        out[k] = dict(reads=sum(valid(r[name]) for r in v for name in ("high","low")),
                      low=sum(e<0 for e in errors),mae=round(sum(map(abs,errors))/len(errors),3),
                      direct=sum(valid(r["direct"]) for r in v),
                      both=sum(r["both_reads"] for r in v),
                      all_three=sum(r["both_reads"] and valid(r["direct"]) for r in v),
                      false_four=sum(observed(q[k]["direct"])==4 and q["difference"]!=4 for q in items),
                      text_only=sum(valid(q["text"]) and not valid(q[k]["direct"]) for q in items))
    out["same"] = sum(observed(q["dense"]["direct"])==observed(q["coarse"]["direct"]) for q in items)
    out["both_correct"] = sum(all(valid(q[v]["direct"]) for v in VIEWS) for q in items)
    return out


def compare(left,right):
    check(len(left)==len(right)==32 and len({x["scene"] for x in left})==32,"incomplete diagnostic")
    changes = {}
    for a,b in zip(left,right,strict=True):
        check(all(a[k]==b[k] for k in ("scene","operands","difference","unit")), "scene mismatch")
        for key in ("text","coarse","dense"):
            x,y = (r[key] if key=="text" else r[key]["direct"] for r in (a,b))
            cell = changes.setdefault(key,{"gained":[],"lost":[]})
            if valid(x)!=valid(y):
                cell["gained" if valid(y) else "lost"].append(a["scene"])
    return dict(before=summarize(left),after=summarize(right),direct_changes=changes)


def report(root=CURRENT):
    a,left = probe(root/"probe/before", START)
    b,right = probe(root/"probe/after", root)
    check(a==b,"changed diagnostic input or runtime")
    old = read(FIXTURE/"manifest.jsonl")
    new = read(root/"data/manifest.jsonl")
    check(not {x["image_sha256"] for x in old} & {x["image_sha256"] for x in new},"repeated diagnostic image")
    return compare(left,right)


if __name__ == "__main__":
    print(json.dumps(report(),indent=2))
