"""Compare matched chart views on the diagnostic panel. No selection or answer changes."""
import argparse
from itertools import combinations
from pathlib import Path

from build_ratio_v14 import check, encode, lines, load, sha
from probe_ratio_v14 import REFERENCE, REF_SHA
from score_dual_v15 import changes
from score_prompt_v10 import read_run
from score_response_v4 import archive

MODELS = ("local", "fixed", "switch")
STATES = ("neither", "axis_only", "labels_only", "both")


def groups(rows):
    """Check the six prompts per scene before joining any model outputs."""
    check(len(rows)==len({r["case_id"] for r in rows})==144, "probe coverage")
    check(len({r["image_sha256"] for r in rows})==48, "image coverage")
    check(len({tuple(r["values"]) for r in rows})==24, "series coverage")
    parts = {"axis":[], "labels":[]}
    for scene in range(1,25):
        block = rows[6*(scene-1):6*scene]
        anchor = block[0]
        check(all(type(r["scene"]) is int and r["scene"]==scene and type(r["expected"]) is int
                  and all(r[k]==anchor[k] for k in ("values","unit","chart_type","tick_step"))
                  for r in block), "scene mismatch")
        check(block[0]["image_sha256"]!=block[3]["image_sha256"], "identical views")
        for label,part in enumerate(parts):
            diff,high,low = triple = block[3*label:3*label+3]
            check([r["role"] for r in triple]==["diff","high","low"] and
                  [r["task"] for r in triple]==["difference","read","read"], "prompt order")
            check(all(r["value_labels"] is bool(label) and r["image_sha256"]==diff["image_sha256"]
                      for r in triple), "incorrect view")
            check(diff["indices"]==anchor["indices"] and len(diff["indices"])==2 and
                  all(type(i) is int and 0<=i<len(diff["values"]) for i in diff["indices"]), "operand indices")
            check([diff["values"][i] for i in diff["indices"]]==diff["operands"]==
                  [high["expected"],low["expected"]] and high["expected"]-low["expected"]==diff["expected"]>0,
                  "wrong target")
            parts[part].append(triple)
        check([r["question"] for r in block[:3]]==[r["question"] for r in block[3:]], "changed prompt")
    return parts


def results(parts,arm,mode):
    def output(q):
        return q["outputs"][arm][mode]

    def tally(items,key):
        flags[key] = {q["case_id"]:output(q)["status"]=="correct" for q in items}
        outs = [output(q) for q in items]
        return dict(n=len(items),correct=sum(flags[key].values()),answer=sum(o["answer_correct"] for o in outs),
                    unit=sum(o["unit_correct"] for o in outs),valid=sum(not o["status"].startswith("invalid_")
                                                                      for o in outs))

    summary,flags,states = {},{},{}
    for name,triples in parts.items():
        diff = tally([x for x,_,_ in triples], name+"_diff")
        read = tally([q for _,a,b in triples for q in (a,b)], name+"_read")
        # Both endpoint reads must have the correct answer and unit.
        paired = [x for x,a,b in triples if output(a)["status"]==output(b)["status"]=="correct"]
        summary[name] = dict(diff=diff,read=read,both_reads=len(paired),
                             direct_wrong_both_reads=[x["case_id"] for x in paired if output(x)["status"]!="correct"])
    for (x,_,_),(y,_,_) in zip(parts["axis"],parts["labels"],strict=True):
        a,b = flags["axis_diff"][x["case_id"]],flags["labels_diff"][y["case_id"]]
        states[x["scene"]] = STATES[a+2*b]
    ids = {s:[i for i,v in states.items() if v==s] for s in STATES}
    flags["both"] = {i:v=="both" for i,v in states.items()}
    summary.update(states={s:len(items) for s,items in ids.items()},state_ids=ids)
    return summary,flags,states


def summarize(rows):
    parts = groups(rows)
    arms = {arm:{} for arm in MODELS}
    comparisons = {a+"_to_"+b:{} for a,b in combinations(MODELS,2)}
    for mode in ("raw","formatted"):
        flags,states = {},{}
        for arm in MODELS:
            arms[arm][mode],flags[arm],states[arm] = results(parts,arm,mode)
        for a,b in combinations(MODELS,2):
            diff = {}
            for key,values in flags[a].items():
                movement = changes(values,flags[b][key])
                diff[key] = dict(movement,net=movement["gained"]-movement["lost"])
            matrix = {s:{t:[] for t in STATES} for s in STATES}
            for scene,old in states[a].items():
                matrix[old][states[b][scene]].append(scene)
            # Strict successes = at least one correct view + both views correct.
            net = diff["axis_diff"]["net"]+diff["labels_diff"]["net"]
            check(net==diff["both"]["net"]+arms[a][mode]["states"]["neither"]-
                  arms[b][mode]["states"]["neither"], "paired gains do not reconcile")
            comparisons[a+"_to_"+b][mode] = dict(diff,transitions=matrix)
    return dict(arms=arms,comparisons=comparisons)


def score(root,replay=False):
    from build_views_v16 import verify
    from train_views_v16 import development
    dev = development(root,True)
    data = root/"data"
    arms,_ = verify(data,images=not replay)
    adapters = dev["adapters"]
    check(len({adapters[k]["adapter_model.safetensors"] for k in MODELS})==3, "duplicate adapters")
    check(sha(REFERENCE)==REF_SHA,"reference drift")
    manifest = data/"probe.jsonl"
    ref = load(REFERENCE)
    cases = {r["case_id"]:r for r in arms["probe"]}
    check(len(cases)==len(arms["probe"])==144,"missing or duplicate ID")
    scores,layouts,runs = {},{},{}
    for name in MODELS:
        scores[name],layouts[name],runs[name] = read_run(root/"probe"/name,cases,ref,adapters[name],manifest)
        check(layouts[name]==layouts["local"],"input tokens changed")
    rows = [dict(case,outputs={arm:scores[arm][key] for arm in MODELS}) for key,case in cases.items()]
    report = dict(scope="Diagnostic only. Raw both requires two strict direct answers. Pair IDs are scenes.",
                  dev=sha(root/"scores/dev.json"),manifest=sha(manifest),runs=runs,**summarize(rows))
    archive(root/"scores",{"probe.json":encode(report),"probe.jsonl":lines(rows)},replay)
    for arm,r in report["arms"].items():
        print(arm,"raw",r["raw"]["states"])
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    score(args.root,args.replay)
