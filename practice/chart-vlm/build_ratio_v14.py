"""Matched v8 continuations. Swap only the requested lower point on 16/48 charts."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random

from build_density_v12 import (ARMS as OLD, DAY, P, PANEL, panel, catalog, check,
                               encode, histories, lines, load, read, sha)

V8 = DAY/"local-gaps-v8"
ARMS = ("control", "balanced")
HIGHS = (83, 89, 121, 125, 127, 129, 133, 134, 139, 143, 145, 146, 149, 151, 152, 153)
FIXED = ((102, 93), (105, 96), (87, 78), (91, 82),
         (103, 93), (108, 98), (64, 54), (78, 68))
COLORS = ("#184F79", "#913D26")


def history():
    return histories()+[DAY/"density-v12/data"/(k+".jsonl") for k in OLD]


def all_pairs(values):
    return set(combinations(sorted(values, reverse=True), 2))


def design():
    prior = [r for path in history() for r in read(path)]
    pairs = panel.historical_pairs(prior)
    seen = {tuple(r["values"]) for r in prior if "values" in r}
    cooccurrence = pairs.union(*(all_pairs(row) for row in seen))
    targets = set(FIXED) | {(h, h-gap) for h in HIGHS for gap in (9, 10)}
    check(len(targets)==40 and not targets & cooccurrence, "repeated comparison")
    rng = Random(141608)
    names = catalog()
    groups = list(names)
    arms = {k:[] for k in (*ARMS, "probe")}
    for i in range(48):
        # Within a block, reverse low positions between two different numeric scenes.
        j = i//2 if i < 16 else i
        group = groups[3*(j%2) + (j//2)%3]
        chart,unit,labels = names[group]
        key = f"ratio-v14-{i+1:02d}"
        step = 20 if i < 24 or i%4 >= 2 else 10
        if i < 16:
            if i%2 == 0:
                hi,a,b = rng.sample(range(5),3)
            else:
                a,b = b,a
            h = HIGHS[i]
            pinned = {hi:h, a:h-9, b:h-10}
        elif i < 24:
            hi,a = rng.sample(range(5),2)
            h,l = FIXED[i-16]
            pinned = {hi:h, a:l}
        elif i < 40:
            which = (i-24)%5
            pinned = {which:step*rng.randrange(2,7) + step//2 + (0,1,-1,0)[(i-24)//4]}
        else:
            pinned = {}
        for _ in range(5000):
            vals = rng.sample(range(step, 8*step),5)
            for index,num in pinned.items():
                vals[index] = num
            if tuple(vals) in seen or len(set(vals))!=5:
                continue
            if any(abs(vals[x]-vals[y]) < 4 for x,y in combinations(range(5),2)
                   if x not in pinned or y not in pinned):
                continue
            shown = all_pairs(vals)
            if not shown & pairs and shown & targets == all_pairs(pinned.values()) & targets:
                break
        else:
            raise ValueError("no distractors for "+key)
        seen.add(tuple(vals))
        common = dict(split="train", case_id=key, chart_type=chart, source_group=group,
                      template_family=f"v3-train-{step}-axis", tick_step=step, value_labels=False,
                      values=vals, color=COLORS[(i%2 if i<16 else (i//4)%2)],
                      image_path=f"images/{key}.png", answer_type="integer", unit=unit)
        if i < 24:
            options = []
            for lo in ([a,b] if i < 16 else [a]):
                x,y = labels[hi],labels[lo]
                options.append(dict(**common, task="difference", indices=[hi,lo],
                                    operand_labels=[x,y], operands=[vals[hi],vals[lo]],
                                    expected=vals[hi]-vals[lo], question=f"读图计算，{x}比{y}多多少{unit}？"))
            arms["control"].append(options[-1])
            arms["balanced"].append(options[0])
            for row in options:
                suffix = "-"+str(row["expected"]) if i < 16 else ""
                arms["probe"].append(dict(row,case_id=key+suffix))
        else:
            if i < 40:
                label = labels[which]
                common.update(task="read", expected=vals[which], read_label=label,
                              question=f"读图回答，{label}有多少{unit}？")
            else:
                common.update(task="highest", expected=labels[vals.index(max(vals))], unit=None,
                              answer_type="label", question="写出图里数量最多的那一项的名称。")
            for rows in arms.values():
                rows.append(common.copy())
    validate(arms)
    return arms,dict(prior_targets=len(pairs), prior_cooccurrences=len(cooccurrence))


def validate(arms):
    ref = arms["control"]
    for name,rows in arms.items():
        check(len(rows)==len({r["case_id"] for r in rows})==(64 if name=="probe" else 48), "case count")
        check(len({tuple(r["values"]) for r in rows})==48,"series count")
        for r in rows:
            if r["task"]=="difference":
                check([r["values"][i] for i in r["indices"]]==r["operands"] and
                      r["operands"][0]-r["operands"][1]==r["expected"],"wrong operands")
        if name=="probe":
            continue
        diff = [r for r in rows if r["task"]=="difference"]
        check(Counter(r["expected"] for r in diff)=={9:4 if name=="control" else 20,
                                                     10:20 if name=="control" else 4},"answer counts")
        check(Counter(r["question"] for r in rows)==Counter(r["question"] for r in ref),"question mix")
        for truth in (9,10):
            check(sum(h>=100>l for h,l in (r["operands"] for r in diff if r["expected"]==truth))==2,
                  "crossing 100")
    for i,(x,y) in enumerate(zip(ref,arms["balanced"],strict=True)):
        if i < 16:
            check({k for k in x if x[k]!=y[k]}=={"question","indices","operands","operand_labels","expected"}
                  and x["indices"][0]==y["indices"][0] and (x["expected"],y["expected"])==(10,9),"swap")
            for offset,case in enumerate((y,x)):
                check(arms["probe"][2*i+offset]==dict(case,case_id=case["case_id"]+"-"+str(case["expected"])),
                      "paired probe")
        else:
            check(x==y==arms["probe"][i+16],"shared question changed")


def audit(folder, counts):
    return dict(**counts, design=sha(Path(__file__)), font=load(PANEL/"audit.json")["font"],
                histories={p.relative_to(P).as_posix():sha(p) for p in history()},
                parent=load(V8/"train/local/train-receipt.json")["artifact_sha256"],
                manifests={k:sha(folder/(k+".jsonl")) for k in (*ARMS,"probe")})


def verify(folder, images=False):
    arms,counts = design()
    seen = {}
    for name,rows in arms.items():
        path = folder/(name+".jsonl")
        for a,b in zip(rows,read(path),strict=True):
            digest = b["image_sha256"]
            check(seen.setdefault(a["image_path"],digest)==digest,"pixel mismatch")
            a["image_sha256"] = digest
        check(path.read_bytes()==lines(rows),"manifest drift "+name)
    previous = {r.get("image_sha256") for path in history() for r in read(path)}
    check(len(seen)==len(set(seen.values()))==48 and not previous.intersection(seen.values()),"image reuse")
    if images:
        for name,digest in seen.items():
            check(sha(folder/name)==digest,"image drift "+name)
    info = audit(folder,counts)
    check((folder/"audit.json").read_bytes()==encode(info),"audit drift")
    return arms,info


def build(folder,font):
    from build_difference_v3 import GEOMETRY,SOURCES
    from build_release_data import Layout,render
    arms,counts = design()
    check(sha(font)==load(PANEL/"audit.json")["font"],"wrong font")
    size,plot,bg,palette = GEOMETRY["train"]
    sources = {s.group:s for pool in SOURCES["train"].values() for s in pool}
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for r in arms["control"]:
        step = r["tick_step"]
        src = sources[r["source_group"]]
        check(r["color"] in palette and (src.unit==r["unit"] or r["task"]=="highest"),"source")
        layout = Layout(r["template_family"],size,plot,step,8*step,False,step==20,bg)
        render(folder/r["image_path"],r["chart_type"],src,layout,r["values"],r["color"],font)
    for name,rows in arms.items():
        for row in rows:
            row["image_sha256"] = sha(folder/row["image_path"])
        (folder/(name+".jsonl")).write_bytes(lines(rows))
    (folder/"audit.json").write_bytes(encode(audit(folder,counts)))
    return verify(folder,True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--font",type=Path)
    args = parser.parse_args()
    if args.font:
        check(not args.root.exists(),"choose a new root")
        check(build(args.root/"data",args.font)==build(args.root/"rebuild",args.font),"render drift")
    print(verify(args.root/"data")[1]["manifests"])
