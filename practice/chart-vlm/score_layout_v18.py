"""Post-decision layout invariance: move all pixels, never change the target value."""
import argparse
from pathlib import Path
from statistics import mean

from build_layout_v18 import dataset
from build_point_v18 import ARMS, check, encode, lines, load, read, sha
from probe_ratio_v14 import REFERENCE, REF_SHA
from score_dual_v15 import changes
from score_point_v18 import score
from score_prompt_v10 import read_run
from score_response_v4 import archive

POSITIONS = ("original","right","down")


def summarize(rows):
    slots = {(r["scene"],r["offset"]):r for r in rows}
    check(len(rows)==len(slots)==48 and set(slots)=={(i,d) for i in range(1,17) for d in (0,1,5)},
          "incomplete layout grid")
    ids = [r["source_id"] for r in rows]
    check(len(set(ids))==48,"duplicate source")
    for i in range(1,17):
        first = slots[i,0]
        for offset in (1,5):
            row = slots[i,offset]
            check(first["moving"]==row["moving"] and
                  row["expected"]-first["expected"]==(offset if row["moving"]=="high" else -offset),
                  "wrong series")
    result = {}
    for arm in ARMS:
        def observed(r,layout):
            out = r["answers"][arm][layout]
            return out["observed"] if out["unit_correct"] and type(out["observed"]) is int else None

        def correct(r,layout):
            value = observed(r,layout)
            flag = r["answers"][arm][layout]["status"]=="correct"
            check(flag==(value==r["expected"]),"invalid strict flag")
            return flag

        table = {}
        for layout in POSITIONS:
            flags = {r["source_id"]:correct(r,layout) for r in rows}
            errors = [abs(observed(r,layout)-r["expected"]) for r in rows if observed(r,layout) is not None]
            entry = dict(correct=sum(flags.values()),usable=len(errors),mae=mean(errors) if errors else None)
            for d in (1,5):
                exact,delta = [],[]
                for i in range(1,17):
                    a,b = slots[i,0],slots[i,d]
                    x,y = observed(a,layout),observed(b,layout)
                    if correct(a,layout) and correct(b,layout):
                        exact.append(i)
                    if None not in (x,y) and y-x==b["expected"]-a["expected"]:
                        delta.append(i)
                entry["step"+str(d)] = dict(exact=exact,delta=delta)
            if layout=="original":
                original = flags
            else:
                entry["changes"] = changes(original,flags)
                entry["changed_numeric"] = [r["source_id"] for r in rows if
                    None not in (observed(r,"original"),observed(r,layout)) and
                    observed(r,"original")!=observed(r,layout)]
            table[layout] = entry
        table["all_equal"] = [r["source_id"] for r in rows if observed(r,"original") is not None and
                              len({observed(r,v) for v in POSITIONS})==1]
        table["all_correct"] = [r["source_id"] for r in rows if all(correct(r,v) for v in POSITIONS)]
        table["all_wrong_unchanged"] = [r["source_id"] for r in rows
                                        if r["source_id"] in table["all_equal"] and not correct(r,"original")]
        for d in (1,5):
            table["step"+str(d)+"_all_exact"] = sorted(set.intersection(
                *(set(table[v]["step"+str(d)]["exact"]) for v in POSITIONS)))
        result[arm] = table
    return result


def audit(root,replay):
    original = score(root,True)
    manifest,items = dataset(root,replay=replay)
    check(sha(REFERENCE)==REF_SHA,"settings drift")
    dev = load(root/"scores/dev.json")
    source = {r["case_id"]:r for r in read(root/"scores/probe.jsonl") if r["moving"]==r["role"]}
    check(len(source)==48,"missing original reads")
    cases = {q["case_id"]:q for q in items}
    scores,runs,sizes = {},{},{}
    for arm in ARMS:
        scores[arm],sizes[arm],runs[arm] = read_run(root/"layout"/arm,cases,load(REFERENCE),
                                                     dev["adapters"][arm],manifest)
        old = {q["case_id"]:q for q in read(root/"probe"/arm/"predictions.jsonl")}
        check(all(old[q["source_id"]]["input_tokens"]==sizes[arm][q["case_id"]] for q in items),"prompt change")
    index = {(q["source_id"],q["layout"]):q["case_id"] for q in items}
    check(len(index)==96,"missing view")
    rows = []
    for key,r in source.items():
        row = {k:r[k] for k in ("scene","moving","expected","unit","offset","chart_type","question")}
        row.update(source_id=key,answers={})
        for a in ARMS:
            out = {"original":r["outputs"][a]["raw"]}
            for v in POSITIONS[1:]:
                case_id = index[key,v]
                q = cases[case_id]
                check(all(r[k]==q[k] for k in ("question","values","expected","offset","moving","scene","unit")),
                      "unpaired layout")
                out[v] = scores[a][case_id]["raw"]
            row["answers"][a] = out
        rows.append(row)
    result = summarize(rows)
    for a in ARMS:
        for d in ("step1","step5"):
            check(result[a]["original"][d]["exact"]==original["arms"][a]["raw"][d]["moving"]["exact"]["ids"],
                  "original score drift")
        print(a,{k:result[a][k]["correct"] for k in POSITIONS},"stable",len(result[a]["all_equal"]),
              "correct throughout",len(result[a]["all_correct"]))
    report = dict(scope="Post hoc rigid shifts, moving reads only, no selection.",runs=runs,
                  manifest=sha(manifest),original=sha(root/"scores/probe.jsonl"),arms=result)
    archive(root/"scores",{"layout.json":encode(report),"layout.jsonl":lines(rows)},replay)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    audit(args.root,args.replay)
