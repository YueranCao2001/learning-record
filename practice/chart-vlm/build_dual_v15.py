"""Two exposures per chart. Only the second requested low point can change."""
import argparse
from collections import Counter
from pathlib import Path
from random import Random

from build_ratio_v14 import (COLORS, DAY, PANEL, P, V8, all_pairs, catalog, check, encode,
                             history as history14, lines, load, panel, read, sha)

ARMS = ("repeat","dual")
SEED = 608
OLD = DAY/"ratio-v14"
# One category vocabulary and the same two prompts per block. The two highs are distinct.
BLOCKS = (("v3-bags",16,17), ("v3-journey",82,71), ("v3-cloth",111,126),
          ("v3-shift",138,135), ("v3-prints",140,144), ("v3-tasting",156,155))
PROBES = (14,15,18,19,150,154,157,158)


def history():
    return history14()+[OLD/k for k in ("data/control.jsonl","data/balanced.jsonl","data/probe.jsonl",
                                        "swap/combined.jsonl")]


def targets(highs):
    return {(h,h-gap) for h in highs for gap in (9,10)}


def setup():
    prior = [r for f in history() for r in read(f)]
    pairs = panel.historical_pairs(prior)
    seen = {tuple(r["values"]) for r in prior if "values" in r}
    co = pairs.union(*(all_pairs(row) for row in seen))
    train = targets([h for _,x,y in BLOCKS for h in (x,y)])
    probe = targets(PROBES)
    check(len(train|probe)==40 and not (train & pairs or probe & co),"historical target collision")
    dev = P/"results/2026-12-14/v3/data/dev/manifest.jsonl"
    protected = set().union(*(all_pairs(r["values"]) for f in (dev,PANEL/panel.MANIFEST) for r in read(f)))
    check(not (train & protected),"target visible in development or v12")
    return seen,pairs,co,train|probe,dict(prior_targets=len(pairs), prior_cooccurrences=len(co),
                                        incidental_train_pairs=sorted(train & co))


def chart(key,group,values,step,colour,annotated,split="train"):
    kind,unit,_ = catalog()[group]
    suffix = "labels" if annotated else "axis"
    return dict(split=split, chart_type=kind, source_group=group, template_family=f"v3-train-{step}-{suffix}",
                tick_step=step, value_labels=annotated, values=values, color=colour,
                image_path=f"images/{key}.png", answer_type="integer", unit=unit)


def ask(common,key,high,low):
    labels = catalog()[common["source_group"]][2]
    a,b = labels[high],labels[low]
    x,y = common["values"][high],common["values"][low]
    return dict(**common, case_id=key, task="difference", indices=[high,low],
                operand_labels=[a,b], operands=[x,y], expected=x-y,
                question=f"读图计算，{a}比{b}多多少{common['unit']}？")


def design():
    seen,pairs,co,planned,stats = setup()
    rng = Random(151608)
    arms = {k:[] for k in (*ARMS,"probe")}
    order = list(range(48))
    Random(SEED).shuffle(order)

    def fill(step,fixed,swap=None,extra=None):
        for _ in range(150000):
            values = rng.sample(range(step,8*step-6),5)
            for i,x in fixed.items():
                values[i] = x
            if len(set(values))!=5 or tuple(values) in seen:
                continue
            shown = all_pairs(values)
            if shown & pairs or (shown & planned)!=all_pairs(fixed.values()) & planned:
                continue
            if any(abs(x-y)<4 for x,y in shown-all_pairs(fixed.values())):
                continue
            if extra and ((values[extra[0]],values[extra[1]]) in co or values[extra[0]]-values[extra[1]] in (9,10)
                          or not 1<=values[extra[0]]-values[extra[1]]<=step*2):
                continue
            if swap:
                i,j = swap
                changed = values.copy()
                changed[i],changed[j] = changed[j],changed[i]
                if tuple(changed) in seen:
                    continue
                seen.add(tuple(changed))
            seen.add(tuple(values))
            if extra:
                planned.add((values[extra[0]],values[extra[1]]))
            return values
        raise ValueError("no admissible chart")

    for block,(group,x,y) in enumerate(BLOCKS):
        high,a,b = rng.sample(range(5),3)
        for j,h in enumerate((x,y)):
            number = block*2+j
            key = f"dual-v15-main-{number+1:02d}"
            step = 10 if h < 70 else 20
            vals = fill(step,{high:h,a:h-9,b:h-10})
            common = chart(key,group,vals,step,COLORS[(j+block)%2],False)
            first = min((2*number,2*number+1),key=order.index)
            for slot in range(2):
                ident = key+("-a" if slot==0 else "-b")
                for arm in ARMS:
                    change = arm=="dual" and 2*number+slot!=first
                    low = (a,b)[1-j if change else j]
                    arms[arm].append(ask(common,ident,high,low))
    groups = list(catalog())
    for k in range(24):
        group = groups[3*(k%2)+(k//2)%3]
        key = f"dual-v15-shared-{k+1:02d}"
        step = 10 if k%4 < 2 else 20
        labelled = k < 8 or (k >= 16 and k%8>=4)
        extra = rng.sample(range(5),2) if k<8 else None
        vals = fill(step,{},extra=extra)
        r = chart(key,group,vals,step,COLORS[(k//4+k%2)%2],labelled)
        names = catalog()[group][2]
        if k < 8:
            r = ask(r,key,*extra)
        elif k < 16:
            i = (k+1)%5
            r.update(case_id=key,task="read",read_label=names[i],expected=vals[i],
                     question=f"读图回答，{names[i]}有多少{r['unit']}？")
        else:
            r.update(case_id=key,task="highest",expected=names[vals.index(max(vals))],unit=None,
                     answer_type="label",question="写出图里数量最多的那一项的名称。")
        for arm in ARMS:
            arms[arm].append(r.copy())

    # Eight independent series. Share positions, palette, render settings and prompts across views.
    for k,h in enumerate(PROBES):
        group = groups[3*(k%2)+(k//2+1)%3]
        high = rng.choice([1,2,3,4])
        a,b = rng.sample([i for i in range(5) if i!=high],2)
        step = 10 if h<70 else 20
        vals = fill(step,{high:h,a:h-9,b:h-10},(a,b))
        for labelled in (False,True):
            scene = k*2+int(labelled)+1
            for swap in (False,True):
                data = vals.copy()
                if swap:
                    data[a],data[b] = data[b],data[a]
                key = f"dual-v15-check-{scene:02d}-"+("swap" if swap else "original")
                common = chart(key,group,data,step,COLORS[(k//2)%2],labelled,"probe")
                common.update(scene=scene, series=k+1, swapped=swap)
                for lo,tag in ((a,"a"),(b,"b")):
                    arms["probe"].append(ask(common,key+"-"+tag,high,lo))

    validate(arms)
    return arms,stats


def validate(arms):
    repeat,dual,probe = [arms[k] for k in (*ARMS,"probe")]
    for arm,items in arms.items():
        check(len(items)==len({q["case_id"] for q in items})==(64 if arm=="probe" else 48),"case count")
        for r in items:
            if r["task"]=="difference":
                x,y = (r["values"][i] for i in r["indices"])
                check(r["operands"]==[x,y] and x-y==r["expected"]>0,"invalid answer")
    for items in (repeat,dual):
        check(Counter(r["expected"] for r in items[:24])=={9:12,10:12},"unmatched exposure")
        check(len({r["image_path"] for r in items})==36,"training image count")
    check(repeat[24:]==dual[24:],"shared tasks changed")
    check(Counter(r["question"] for r in repeat)==Counter(r["question"] for r in dual),"prompt counts")
    order = list(range(48))
    Random(SEED).shuffle(order)
    seen = set()
    for i in order:
        a,b = repeat[i],dual[i]
        check(a["case_id"]==b["case_id"] and a["image_path"]==b["image_path"],"order mismatch")
        if a["image_path"] in seen:
            check({k for k in a if a[k]!=b[k]}=={"question","indices","operand_labels","operands","expected"}
                  and a["expected"]+b["expected"]==19 and a["indices"][0]==b["indices"][0],"second exposure")
        else:
            check(a==b,"first exposure changed")
            seen.add(a["image_path"])
    for i in range(0,24,2):
        check(repeat[i]["question"]==repeat[i+1]["question"] and
              {dual[i]["expected"],dual[i+1]["expected"]}=={9,10},"exposure pattern")
    training = set().union(*(all_pairs(r["values"]) for r in repeat))
    check(not training & set(tuple(r["operands"]) for r in probe),"probe target visible in training")
    for i in range(0,64,4):
        a,b,c,d = probe[i:i+4]
        check([r["expected"] for r in (a,b,c,d)]==[9,10,10,9] and
              [a["question"],b["question"]]==[c["question"],d["question"]],"probe order")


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
    check(len(seen)==len(set(seen.values()))==68 and not previous.intersection(seen.values()),"image reuse")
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
    by_path = {r["image_path"]:r for rows in arms.values() for r in rows}
    for r in by_path.values():
        step = r["tick_step"]
        src = sources[r["source_group"]]
        check(r["color"] in palette and (src.unit==r["unit"] or r["task"]=="highest"),"source")
        layout = Layout(r["template_family"],size,plot,step,8*step,r["value_labels"],step==20,bg)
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
