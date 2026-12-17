"""Paired v26 diagnosis on archived 8- and 10-interval charts. No gate or model choice."""
import argparse
from pathlib import Path

from audit_guard_v24 import LOCK, PANEL, V23, archived
from audit_triad_v23 import summarize
from build_scale_v25 import DECISION, MANIFEST, scale
from plot_axis_v26 import plot
from transfer_layout_v19 import (REFERENCE, archive, changes, check, encode, lines,
                                 load, read_cases, read_run, sha)

V25 = V23.parent/"residual-v25"
PLAN = "54ca7b72bf8887b7df53264d237793cf41227a921b396ca1fb0a240adfc7394c"
TEN = "e96d789ee9017f35448a6347151b5527ffa61ffc36b5c488eb17a6ac4e91bc82"
SCALE_SCORE = "200336ef3c81e078031d579e86c096d9aea85547115e43a853b1835f1f18df67"
ARMS = ("base","parent","repeat","axis")


def paired_ids(eight,ten):
    """Require a bijection on unlabelled questions, not merely two equally long files."""
    axis = {k:q for k,q in eight.items() if q["value_labels"] is False}
    ids = {q["original_case"]:k for k,q in ten.items()}
    check(len(ten)==len(ids)==len(axis)==96 and ids.keys()==axis.keys(), "incomplete scale pairs")
    for k,i in ids.items():
        q,z = axis[k],ten[i]
        check(q["case_id"]==k and z["case_id"]==i and z["top_tick"]==10*q["tick_step"]
              and z["image_sha256"]!=q["image_sha256"], "incorrect scale image")
        for field,value in q.items():
            if field=="image_sha256":
                continue
            if field in ("case_id","image_id","pair_id","image_path"):
                value = value.replace("triangle-v23","scale-v25")
            check(z[field]==value, "changed paired field: "+field)
    return ids


def panels():
    # archived() authenticates the v23 base and v21 late runs and recomputes the v23 stop.
    eight, reference, parent, scores, runs, _ = archived()
    path = V25/"scale/data"/MANIFEST
    check(sha(path)==TEN and sha(V25/"scores/scale.json")==SCALE_SCORE, "v25 panel drift")
    scale(V25)  # replay the v25 stop, source image identities and renderer inventory
    prior = load(V25/"scores/scale.json")
    check(sha(path.parent/"audit.json")==prior["render"], "v25 rendering changed")
    ten = read_cases(path)
    ids = paired_ids(eight,ten)
    base, sizes, run = read_run(V25/"scale/base",ten,load(REFERENCE),None,path)
    check(run==prior["runs"]["base"] and all(reference[k]==sizes[i] for k,i in ids.items()),
          "archived scale predictions or prompt sizes changed")
    return ({"eight":eight,"ten":ten}, ids, parent, {"eight":reference,"ten":sizes},
            {"eight":{m:scores[m] for m in ARMS[:2]},"ten":{"base":base}},
            {"eight":{m:runs[m] for m in ARMS[:2]},"ten":{"base":run}})


def join(cases,ids,scores):
    rows = []
    for k,q in cases["eight"].items():
        row = dict(q,outputs={m:scores["eight"][m][k] for m in ARMS})
        if k in ids:
            i = ids[k]
            companion = cases["ten"][i]
            row["ten"] = dict(case_id=i,image_sha256=companion["image_sha256"],
                              top_tick=companion["top_tick"],outputs={m:scores["ten"][m][i] for m in ARMS})
        rows.append(row)
    return rows


def near(q):
    step = q["tick_step"]
    value = q["expected"]
    return min(value%step,(-value)%step)<=1


def valid(answer):
    return type(answer["observed"]) is int and answer["unit_correct"] is True


def compare(rows,arm):
    """Report accuracy changes separately from changes in numerical answers."""
    by_id = {q["case_id"]:q for q in rows}
    check(rows and len(rows)==len(by_id), "duplicate or absent comparisons")
    adjacent = {i for i,q in by_id.items() if near(q)}
    flags,values,views = {},{},{}
    for view in ("eight","ten"):
        observed = {i:(q if view=="eight" else q["ten"])["outputs"][arm]["formatted"]
                    for i,q in by_id.items()}
        flags[view] = {i:a["status"]=="correct" for i,a in observed.items()}
        values[view] = {i:a["observed"] for i,a in observed.items() if valid(a)}
        check(all(flags[view][i]==(values[view].get(i)==q["expected"]) for i,q in by_id.items()),
              "invalid strict flag")
        off = [i for i,v in values[view].items() if abs(v-by_id[i]["expected"])==1]
        views[view] = dict(correct=sum(flags[view].values()),valid=len(values[view]),
                           off_one=len(off),off_one_ids=off,near_n=len(adjacent),
                           near_off_one=sum(i in adjacent for i in off))
    delta = changes(flags["eight"],flags["ten"])
    both = [i for i in by_id if i in values["eight"] and i in values["ten"]]
    changed = [i for i in both if values["eight"][i]!=values["ten"][i]]
    wrong = [i for i in both if values["eight"][i]==values["ten"][i] and not flags["eight"][i]]
    joint = [i for i in by_id if flags["eight"][i] and flags["ten"][i]]
    return dict(n=len(rows),**views,both_correct=delta["kept"],both_correct_ids=joint,eight_only=delta["lost"],
                ten_only=delta["gained"],both_wrong=delta["missed"],stable_wrong=len(wrong),
                stable_wrong_ids=wrong,comparable=len(both),changed_numbers=len(changed),
                changed_ids=changed,eight_only_ids=delta["lost_ids"],ten_only_ids=delta["gained_ids"])


def annotated(rows):
    flags = {m:{q["case_id"]:q["outputs"][m]["formatted"]["status"]=="correct" for q in rows}
             for m in ARMS}
    comparisons = {}
    for a,b in (("base","repeat"),("base","axis"),("parent","repeat"),("parent","axis"),("repeat","axis")):
        left,right = flags[a],flags[b]
        diff = changes(left,right)
        diff.update(kept_ids=[i for i in left if left[i] and right[i]],
                    missed_ids=[i for i in left if not left[i] and not right[i]],
                    net=diff["gained"]-diff["lost"])
        comparisons[a+"_to_"+b] = diff
    return dict(n=len(rows),correct={m:sum(t.values()) for m,t in flags.items()},changes=comparisons)


def statistics(rows):
    stats = summarize(rows)
    check(all(("ten" in q)==(q["value_labels"] is False) for q in rows)
          and len({q["ten"]["case_id"] for q in rows if "ten" in q})==96, "unmatched axis views")
    paired,labels = {},{}
    for step in (None,10,20):
        block = [q for q in rows if step is None or q["tick_step"]==step]
        n = 48 if step is None else 24
        for task in ("read","difference"):
            part = [q for q in block if q["task"]==task and not q["value_labels"]]
            check(len(part)==n, "unbalanced scale sample")
            paired[task if step is None else f"{task}_{step}"] = {m:compare(part,m) for m in ARMS}
        part = [q for q in block if q["task"]=="difference" and q["value_labels"]]
        check(len(part)==n, "unbalanced labelled sample")
        labels["all" if step is None else f"step_{step}"] = annotated(part)
    original = load(V25/"scores/scale.json")["groups"]
    for key,arms in paired.items():
        a,b = arms["base"],original[key]["base"]
        check((a["eight"]["correct"],a["ten"]["correct"],a["both_correct"],a["changed_numbers"])==
              (b["old"],b["new"],b["changes"]["kept"],b["changed_numbers"]), "v25 base score drift")
    reads = [q for q in rows if "ten" in q and q["task"]=="read"]
    def hits(name):
        ids = set(paired["read"][name]["both_correct_ids"])
        return {q["case_id"]:q["case_id"] in ids for q in reads}
    primary = changes(hits("repeat"),hits("axis"))
    primary.update(metric="Both-scale strict read accuracy, axis minus repeat",
                   net=primary["gained"]-primary["lost"],
                   by_scene={str(i):sum((q["case_id"] in primary["gained_ids"])-
                                       (q["case_id"] in primary["lost_ids"])
                                       for q in reads if q["scene"]==i) for i in range(1,17)})
    return dict(**stats,primary=primary,paired=paired,annotated=labels)


def report(root,dev):
    check(dev["candidate"]=="axis" and dev["plan"]==PLAN and (root/"scores/dev.json").read_bytes()==encode(dev),
          "development identity mismatch")
    cases, ids, parent, sizes, scores, runs = panels()
    adapters = dev["adapters"]
    check(set(adapters)==set(ARMS[1:]) and adapters["parent"]==parent and
          len({h["adapter_model.safetensors"] for h in adapters.values()})==3, "unexpected models")
    for view,path in (("eight",V23/"transfer/data"/MANIFEST),("ten",V25/"scale/data"/MANIFEST)):
        for m in ARMS:
            if m in scores[view]:
                continue
            output,layout,run = read_run(root/"post"/view/m,cases[view],load(REFERENCE),adapters[m],path)
            check(layout==sizes[view],"changed prompt lengths")
            scores[view][m],runs[view][m] = output,run
    rows = join(cases,ids,scores)
    result = dict(scope="Seen chart diagnosis only. Never for tuning, selection, or release. "
                        "The 192 eight-interval questions include 96 paired to ten-interval charts.",
                  definitions="Formatted strict; number changes and stable errors require two integer answers "
                              "with correct units. Stable wrong = same wrong number. Off by one is exact "
                              "absolute error 1. Near = target within 1 of a tick, including zero.",
                  decisions=dict(v23=LOCK,v25=DECISION),manifests=dict(eight=PANEL,ten=TEN),
                  script=sha(Path(__file__)),plot=sha(Path(__file__).with_name("plot_axis_v26.py")),
                  dev=sha(root/"scores/dev.json"),runs=runs,**statistics(rows))
    return result,rows


def audit(root,replay):
    from train_axis_v26 import development
    result,rows = report(root,development(root,True))
    archive(root/"scores",{"seen.json":encode(result),"seen.jsonl":lines(rows),"seen.svg":plot(result)},replay)
    for key,arms in result["paired"].items():
        print(key,"both correct",{m:d["both_correct"] for m,d in arms.items()})
    print("Labelled differences",result["annotated"]["all"]["correct"])
    print("Both-scale reads, axis minus repeat",result["primary"]["net"],"of 48")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    audit(args.root,args.replay)
