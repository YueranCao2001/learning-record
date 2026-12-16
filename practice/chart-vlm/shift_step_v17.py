"""Post-decision reverse the observed residue shortcut without changing the correct gap."""
import argparse
from collections import Counter
from pathlib import Path

from build_step_v17 import (all_pairs, check, encode, history, lines, load, panel, read, sha, verify, TOP)
from pixel_step_v17 import check_pair
from score_response_v4 import archive
from score_dual_v15 import changes
from score_prompt_v10 import read_run
from probe_ratio_v14 import REFERENCE, REF_SHA
from train_step_v17 import development

MODELS = ("local","repeat","paired")


def rule(r):
    return 10 if any(x%4==1 for x in r["operands"]) else 9


def shifted(row):
    q = row.copy()
    delta = 1 if q["moving"]=="high" else -1
    values = list(row["values"])
    for i in row["indices"]:
        values[i] += delta
    q.update(values=values,operands=[values[i] for i in row["indices"]],shift=delta,
             source_id=row["case_id"],case_id=row["case_id"].replace("-probe-","-shift-"),
             image_path=row["image_path"].replace("-probe-","-shift-"))
    q.pop("image_sha256")
    check(q["operands"][0]-q["operands"][1]==q["expected"]==q["gap"] and
          rule(row)==row["gap"] and rule(q)!=q["gap"],"gap or residue")
    return q


def design(arms):
    old = [r for f in history() for r in read(f)]
    known = panel.historical_pairs(old)
    series = {tuple(r["values"]) for r in old if "values" in r}
    series.update(tuple(r["values"]) for rows in arms.values() for r in rows)
    known.update(*(all_pairs(v) for v in series))
    for name,rows in arms.items():
        check(all(rule(r)==r["expected"] for r in rows if r["task"]=="difference"),"rule drift "+name)
    cases = []
    for i in range(1,13):
        base = [r for r in arms["probe"] if r["scene"]==i and r["role"]=="diff"]
        block = [shifted(r) for r in base]
        if any(max(q["values"])>197 or tuple(q["operands"]) in known or tuple(q["values"]) in series or
               min(a-b for a,b in all_pairs(q["values"]))<4 for q in block):
            continue
        cases.extend(block)
    check(len(cases)==32 and len({tuple(q["operands"]) for q in cases})==16,"fresh targets")
    check(Counter((q["chart_type"],q["moving"]) for q in cases)==
          {(kind,move):8 for kind in ("line","bar") for move in ("high","low")},"blocked balance")
    return cases


def dataset(root,font=None,replay=False):
    arms,info = verify(root/"data",not replay)
    cases = design(arms)
    folder = root/"shift/data"
    manifest = folder/"manifest.jsonl"
    if font:
        from build_difference_v3 import GEOMETRY,SOURCES
        from build_release_data import Layout,render
        size,plot,bg,_ = GEOMETRY["train"]
        src = {s.group:s for pool in SOURCES["train"].values() for s in pool}
        check(sha(font)==info["font"] and not replay,"font")
        (folder/"images").mkdir(parents=True,exist_ok=False)
        for q in cases:
            layout = Layout(q["template_family"],size,plot,20,TOP,q["value_labels"],True,bg)
            render(folder/q["image_path"],q["chart_type"],src[q["source_group"]],layout,q["values"],q["color"],font)
            q["image_sha256"] = sha(folder/q["image_path"])
        for i in sorted({q["scene"] for q in cases}):
            for flag in (False,True):
                a,b = sorted([q for q in cases if q["scene"]==i and q["value_labels"]==flag],key=lambda q:q["gap"])
                check_pair(folder,a,b,flag)
        manifest.write_bytes(lines(cases))
    for q,r in zip(cases,read(manifest),strict=True):
        q["image_sha256"] = r["image_sha256"]
        if not replay:
            check(sha(folder/q["image_path"])==q["image_sha256"],"changed shifted image")
    check(lines(cases)==manifest.read_bytes() and len({q["image_sha256"] for q in cases})==32,"manifest drift")
    meta = dict(script=sha(Path(__file__)),manifest=sha(manifest),source=info["manifests"]["probe"],
                scenes=sorted({q["scene"] for q in cases}),font=info["font"],
                rule="If an operand has residue 1 modulo 4, answer 10. Else answer 9.")
    archive(folder,{"audit.json":encode(meta)},not font)
    return manifest,cases

def summarize(rows):
    summary = {}
    for a in MODELS:
        results = {}
        for v,flag in (("axis",False),("labels",True)):
            items = [r for r in rows if r["value_labels"]==flag]
            check(len(items)==16,"view count")
            def raw(r,phase):
                return r["answers"][a][phase]
            def flags(phase):
                return {r["source_id"]:raw(r,phase)["status"]=="correct" for r in items}
            source,after = flags("before"),flags("after")
            diff = changes(source,after)
            def pairs(correct):
                return [i for i in sorted({r["scene"] for r in items})
                        if all(correct[r["source_id"]] for r in items if r["scene"]==i)]
            # A rule-following reversal needs specific numeric outputs, not just a lost correct answer.
            flipped = [r["source_id"] for r in items if source[r["source_id"]] and
                       raw(r,"after")["unit_correct"] and raw(r,"after")["observed"]==19-r["gap"]]
            same = [r["source_id"] for r in items if
                    all(raw(r,"before")[k]==raw(r,"after")[k] for k in ("status","observed","observed_unit"))]
            results[v] = dict(before=sum(source.values()),after=sum(after.values()),pairs_before=pairs(source),
                              pairs_after=pairs(after),changes=diff,rule_reversal=flipped,same=same)
        summary[a] = results
    return summary


def score(root,replay=False):
    meta = development(root,True)
    manifest,qs = dataset(root,replay=replay)
    check(sha(REFERENCE)==REF_SHA,"reference")
    source = {q["case_id"]:q for q in read(root/"scores/probe.jsonl")}
    scores,runs,layouts = {},{},{}
    for arm in MODELS:
        cases = {q["case_id"]:q for q in qs}
        scores[arm],layouts[arm],runs[arm] = read_run(root/"shift"/arm,cases,load(REFERENCE),
                                                     meta["adapters"][arm],manifest)
        check(layouts[arm]==layouts["local"],"prompt mismatch")
        old = {r["case_id"]:r for r in read(root/"probe"/arm/"predictions.jsonl")}
        check(all(old[q["source_id"]]["input_tokens"]==layouts[arm][q["case_id"]] for q in qs),"length")
    rows = []
    for q in qs:
        prev = source[q["source_id"]]
        row = {k:q[k] for k in ("case_id","source_id","scene","gap","shift","value_labels","operands")}
        row["original"] = prev["operands"]
        row["answers"] = {a:dict(before=prev["outputs"][a]["raw"],after=scores[a][q["case_id"]]["raw"])
                          for a in MODELS}
        rows.append(row)
    result = dict(scope="Post hoc counterexamples only. No selection.",manifest=sha(manifest),
                  original=sha(root/"scores/probe.jsonl"),runs=runs,arms=summarize(rows))
    archive(root/"scores",{"shift.json":encode(result),"shift.jsonl":lines(rows)},replay)
    for arm,views in result["arms"].items():
        print(arm,[(v,r["before"],r["after"],len(r["rule_reversal"])) for v,r in views.items()])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--font",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.font:
        check(not args.replay,"no rebuilding during replay")
        print(dataset(args.root,args.font)[0])
    else:
        score(args.root,args.replay)
