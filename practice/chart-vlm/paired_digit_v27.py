"""Post-decision v27 read diagnostics. Neither gate nor candidate can be changed here."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from transfer_digit_v27 import panel, score
from transfer_layout_v19 import (
    MANIFEST, REFERENCE, archive, changes, check, encode, lines, load, read, read_cases, read_run, sha,
)

ARMS = ("base", "parent", "plain", "digit")
READS = "reads.jsonl"


def select(cases):
    subset = {k:q for k,q in cases.items() if q["task"]=="read"}
    slots = {(q["scene"], q["value_labels"], q["role"]) for q in subset.values()}
    check(len(cases)==192 and len(subset)==96 and
          slots==set(product(range(1,17),(False,True),"hml")), "incomplete read subset")
    check(len({q["image_sha256"] for q in subset.values()})==32, "read image coverage")
    return subset


def prepare(root, *, create=False, replay=False):
    decision = root/"scores/transfer.json"
    check(decision.is_file(), "diagnostics locked until transfer is scored")
    saved = load(decision)
    check(saved["candidate"]=="digit" and set(saved["transfer_checks"])=={"axis","labels","probes"},
          "missing formal decision")
    # Replay the full development, image audit and transfer before touching a diagnostic file.
    frozen = panel(root)
    report = score(root,frozen,True)
    check(encode(report)==decision.read_bytes(), "decision drift")
    folder = root/"transfer/data"
    if not replay:
        check((folder/"images").is_dir(), "need original images for local runs")
    cases = read_cases(folder/MANIFEST)
    subset = select(cases)
    archive(folder,{READS:lines(subset.values())},not create or (folder/READS).exists())
    return cases,subset,report


def pair(root,cases,subset,decision):
    path = root/"transfer/data"
    adapters = load(root/"scores/dev.json")["adapters"]
    check(set(adapters)==set(ARMS[1:]) and adapters["digit"]==decision["adapter"]
          and len({a["adapter_model.safetensors"] for a in adapters.values()})==3,
          "unexpected adapter set")
    scores,runs = {},{}
    for m in ("base","digit","parent","plain"):
        official = m in ("base","digit")
        folder = root/("transfer" if official else "extra")/m
        inputs = cases if official else subset
        manifest = path/(MANIFEST if official else READS)
        scores[m],sizes,runs[m] = read_run(folder,inputs,load(REFERENCE),adapters.get(m),manifest)
        if official:
            check(runs[m]==decision["runs"][m], "changed formal run")
        if m=="base":
            reference = sizes
        check(sizes=={k:reference[k] for k in inputs}, "prompt length drift")
    return [dict(q,outputs={m:scores[m][k] for m in ARMS}) for k,q in subset.items()],runs


def numeric(q,m):
    item = q["outputs"][m]["formatted"]
    value = item["observed"]
    valid = type(value) is int and item["unit_correct"] is True
    check((item["status"]=="correct")==bool(valid and value==q["expected"]), "strict score drift")
    return value if valid else None


def annotate(rows,training):
    # Values refer to this round's training only, independent of source/label.
    targets = Counter(q["expected"] for q in training)
    visible = {v for q in training for v in q["values"]}
    check(targets.keys()<=visible, "training value drift")
    repeats = Counter(q["expected"] for q in rows if not q["value_labels"])
    output = []
    for q in rows:
        x,s = q["expected"],q["tick_step"]
        exposure = "target" if targets[x] else "background_only" if x in visible else "absent"
        band = "above_10" if x>10*s else "above_8_to_10" if x>8*s else "through_8"
        values = {m:numeric(q,m) for m in ARMS}
        output.append(dict(q,numeric=values,band=band,training=exposure,training_count=targets[x],
                           occurrences_per_view=repeats[x]))
    return output


def correct(q,m):
    return q["numeric"][m]==q["expected"]


def delta(part,a,b):
    flags = [{q["case_id"]:correct(q,m) for q in part} for m in (a,b)]
    d = changes(*flags)
    d["net"] = d["gained"]-d["lost"]
    return d


def counts(part):
    return dict(n=len(part),correct={m:sum(correct(q,m) for q in part) for m in ARMS})


def summary(part):
    kept = [q for q in part if correct(q,"parent")]
    missed = [q for q in part if not correct(q,"parent")]
    net = delta(part,"plain","digit")
    def split(rows):
        return dict(**counts(rows),plain_to_digit=delta(rows,"plain","digit"))
    retained,new = split(kept),split(missed)
    check(retained["plain_to_digit"]["net"] + new["plain_to_digit"]["net"]==net["net"],
          "retention split mismatch")
    return dict(**counts(part),plain_to_digit=net,parent_correct=retained,parent_wrong=new)


def errors(part,m):
    pairs = [(q["numeric"][m],q["expected"]) for q in part if q["numeric"][m] is not None]
    exact = sum(v==x for v,x in pairs)
    last_only = sum(v>=0 and v!=x and str(v)[:-1]==str(x)[:-1] for v,x in pairs)
    return dict(n=len(part),valid_integer_and_unit=len(pairs),invalid_or_wrong_unit=len(part)-len(pairs),
                correct=exact,last_digit_correct=sum(v>=0 and v%10==x%10 for v,x in pairs),
                last_digit_only_wrong=last_only,other_numeric_wrong=len(pairs)-exact-last_only,
                off_by_one=sum(abs(v-x)==1 for v,x in pairs))


def group(rows):
    def cut(field,levels):
        return {k:counts([q for q in rows if q[field]==k]) for k in levels}
    return dict(**summary(rows),errors={m:errors(rows,m) for m in ARMS},
                versus_digit={m:delta(rows,m,"digit") for m in ("base","parent")},
                by_band=cut("band",("through_8","above_8_to_10","above_10")),
                above_eight=counts([q for q in rows if q["expected"]>8*q["tick_step"]]),
                by_training=cut("training",("target","background_only","absent")),
                repeated_value=counts([q for q in rows if q["occurrences_per_view"]>1]),
                by_last_digit={str(i):counts([q for q in rows if q["expected"]%10==i])
                               for i in range(10)})


def run(root,replay):
    cases,subset,decision = prepare(root,replay=replay)
    rows,runs = pair(root,cases,subset,decision)
    training = root/"data/manifest.jsonl"
    rows = annotate(rows,read(training))
    groups = {"read_total":group(rows)}
    for label,name in ((False,"read_axis"),(True,"read_labels")):
        groups[name] = group([q for q in rows if q["value_labels"] is label])
    formal = decision["metrics"]["probes"]["formatted"]["correct"]
    check(all(groups["read_total"]["correct"][m]==formal[m] for m in ("base","digit")),
          "formal score mismatch")
    report = dict(scope="Post-decision read diagnostics only. No selection or release decision.",
                  definitions="Strict formatted hits. Numeric = integer with correct unit. Last-digit-only "
                              "errors preserve the decimal prefix. Heights are strictly above the stated "
                              "tick count. Exposure is numeric value in this training round, ignoring "
                              "source and label. Repetition counts one view per scene and role.",
                  decision=sha(root/"scores/transfer.json"),script=sha(Path(__file__)),
                  subset=sha(root/"transfer/data"/READS),training=sha(training),runs=runs,groups=groups)
    archive(root/"scores",{"paired.json":encode(report),"paired.jsonl":lines(rows)},replay)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    for action in ("prepare","score","replay"):
        mode.add_argument("--"+action,action="store_true")
    args = parser.parse_args()
    if args.prepare:
        _,subset,_ = prepare(args.root,create=True)
        print("Read cases",len(subset))
    else:
        for name,item in run(args.root,args.replay)["groups"].items():
            print(name,item["correct"],"parent hits retained",item["parent_correct"]["correct"])
