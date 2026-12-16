"""Counterfactual gap-9/10 charts. Pair or repeat with matched labels, prompts and targets."""
import argparse
from collections import Counter
from pathlib import Path
from random import Random

from build_views_v16 import (COLORS, DAY, PANEL, P, SEED, V8, all_pairs, ask, catalog, chart, check,
                             encode, history as history16, lines, load, panel, read, sha)

ARMS = ("repeat","paired")
TRAIN = (1,13,6,18,3,11,8,16)
PROBE = (0,5,7,2,4,9,15,10,12,17,19,14)
TOP = 200


def history():
    return history16()+[DAY/"views-v16/data"/(name+".jsonl") for name in ("fixed","switch","probe")]


def operands(index,gap):
    h = 159+4*(index//2)+index%2
    return h+(gap-9)*(index%2),h-9-(gap-9)*(1-index%2)


def endpoints(ids):
    return {x for i in ids for g in (9,10) for x in operands(i,g)}


def design():
    prior = [r for f in history() for r in read(f)]
    pairs = panel.historical_pairs(prior)
    seen = {tuple(r["values"]) for r in prior if "values" in r}
    co = pairs.union(*(all_pairs(row) for row in seen))
    planned = {operands(i,g) for i in TRAIN+PROBE for g in (9,10)}
    check(len(planned)==40 and not planned & co,"historical comparison")
    train_values,probe_values = endpoints(TRAIN),endpoints(PROBE)
    check(not train_values & probe_values,"shared endpoint")
    rng = Random(171608)
    names = catalog()
    groups = list(names)
    arms = {k:[] for k in (*ARMS,"probe")}

    def fill(index,hi=None,lo=None):
        forbidden = train_values if index in PROBE else probe_values
        pool = sorted(set(range(25,197))-forbidden)
        for _ in range(50000):
            base = rng.sample(pool,5)
            versions = {}
            for gap in (9,10) if index is not None else (0,):
                values = base.copy()
                target = set()
                if index is not None:
                    values[hi],values[lo] = operands(index,gap)
                    target = {operands(index,gap)}
                visible = all_pairs(values)
                if (len(set(values))!=5 or tuple(values) in seen or visible & pairs or
                        visible & planned!=target or any(a-b<5 for a,b in visible)):
                    break
                versions[gap] = values
            else:
                seen.update(tuple(v) for v in versions.values())
                return versions
        raise ValueError("distractors exhausted")

    def make(index,num,group,hi,lo,colour,split):
        versions = fill(index,hi,lo)
        result = {}
        for gap,values in versions.items():
            for labels in (False,True):
                key = f"step-v17-{split}-{num:02d}-{gap}-"+("labels" if labels else "axis")
                common = chart(key,group,values,20,colour,labels,split)
                common.update(scene=num,gap=gap,moving="high" if index%2 else "low",top_tick=TOP)
                result[gap,labels] = common
        return result

    # In each block both scenes have the same style and prompt. First show A9 and B10
    # in both views. For the second pass repeat them, or use B9 and A10 respectively.
    prompts = set()
    for b,group in enumerate(("v3-bags","v3-journey","v3-shift","v3-cloth")):
        hi,lo = rng.sample(range(5),2)
        sides = [make(TRAIN[2*b+j],2*b+j+1,group,hi,lo,COLORS[b//2],"train") for j in range(2)]
        for gap in (9,10):
            for labels in (False,True):
                for visit in (0,1):
                    key = f"step-v17-train-{len(arms['paired'])+1:02d}"
                    for arm in ARMS:
                        side = (gap-9) ^ (b%2) ^ (visit if arm=="paired" else 0)
                        q = ask(sides[side][gap,labels],key,hi,lo)
                        prompts.add(q["question"])
                        arms[arm].append(q)
    # First appearances must really precede the replacements in the shuffled training order.
    order = list(range(48))
    Random(SEED).shuffle(order)
    slots = [i for i in order if i<32]
    first = [i for i in range(0,32,2)]
    second = [i+1 for i in first]
    rng.shuffle(first)
    rng.shuffle(second)
    for arm in ARMS:
        source = arms[arm].copy()
        for slot,i in zip(slots,first+second,strict=True):
            arms[arm][slot] = source[i]

    for j in range(16):
        group = groups[3*(j%2)+(j//2)%3]
        labels = names[group][2]
        key = f"step-v17-review-{j+1:02d}"
        vals = fill(None)[0]
        item = chart(key,group,vals,20,COLORS[(j+j//4)%2],j%8>=4)
        item.update(top_tick=TOP)
        if j<8:
            i = (j+2)%5
            item.update(case_id=key,task="read",read_label=labels[i],expected=vals[i],
                        question=f"读图回答，{labels[i]}有多少{item['unit']}？")
        else:
            text = ("写出图里数量最多的那一项的名称。","哪一项的数量最高？请用图中的原名作答。")
            item.update(case_id=key,task="highest",expected=labels[vals.index(max(vals))],
                        question=text[(j%2+j//2)%2],unit=None,answer_type="label")
        for arm in ARMS:
            arms[arm].append(item.copy())

    for j,index in enumerate(PROBE):
        group = groups[3*(j%2)+(j//2)%3]
        labels = names[group][2]
        options = [(i,k) for i in range(5) for k in range(5) if i!=k and
                   f"读图计算，{labels[i]}比{labels[k]}多多少{names[group][1]}？" not in prompts]
        hi,lo = rng.choice(options)
        for common in make(index,j+1,group,hi,lo,COLORS[(j//2+j//6)%2],"probe").values():
            key = Path(common["image_path"]).stem
            q = dict(ask(common,key+"-diff",hi,lo),role="diff")
            prompts.add(q["question"])
            arms["probe"].append(q)
            for role,pos in (("high",hi),("low",lo)):
                arms["probe"].append(dict(**common,case_id=key+"-"+role,role=role,task="read",
                                          expected=common["values"][pos],read_label=labels[pos],
                                          question=f"读图回答，{labels[pos]}有多少{common['unit']}？"))
    validate(arms)
    return arms,dict(prior_targets=len(pairs), prior_cooccurrences=len(co), target_pairs=len(planned),
                     train_endpoints=sorted(train_values), probe_endpoints=sorted(probe_values),
                     lookup={k:lookup(arms[k]) for k in arms})


def lookup(rows):
    counts = {}
    for q in rows:
        if q["task"]=="difference":
            key = tuple(q[k] for k in ("question","color","tick_step","chart_type","value_labels","moving"))
            counts.setdefault(key,Counter())[q["expected"]] += 1
    return dict(keys=len(counts),correct=sum(max(s.values()) for s in counts.values()),
                n=sum(sum(s.values()) for s in counts.values()))


def validate(arms):
    repeat,paired,probe = (arms[k] for k in (*ARMS,"probe"))
    for name,items in arms.items():
        check(len(items)==len({q["case_id"] for q in items})==(144 if name=="probe" else 48),"case count")
        stats = lookup(items)
        check(stats["correct"]*2==stats["n"]==(48 if name=="probe" else 32),"question shortcut")
        for q in items:
            labels = catalog()[q["source_group"]][2]
            check(q["tick_step"]==20 and q["top_tick"]==TOP,"changed axis")
            if q["task"]=="difference":
                i,j = q["indices"]
                h,l = q["values"][i],q["values"][j]
                check(q["expected"]==h-l==q["gap"] and [h,l]==q["operands"] and
                      [labels[i],labels[j]]==q["operand_labels"],"incorrect difference")
            elif q["task"]=="read":
                check(q["expected"]==q["values"][labels.index(q["read_label"])],"wrong reading")
            else:
                check(q["task"]=="highest" and q["expected"]==labels[q["values"].index(max(q["values"]))],
                      "wrong maximum")
    for rows,count in ((paired,8),(probe,12)):
        for num in range(1,count+1):
            block = [q for q in rows if q.get("scene")==num and q["task"]=="difference"]
            base = next(q for q in block if q["gap"]==9)
            high,low = base["indices"]
            check(len(block)==4 and {(q["gap"],q["value_labels"]) for q in block}==
                  {(g,v) for g in (9,10) for v in (False,True)},"missing view")
            for q in block:
                values = list(base["values"])
                if base["moving"]=="high":
                    values[high] += q["gap"]-9
                else:
                    values[low] -= q["gap"]-9
                check(q["values"]==values and all(q[k]==base[k] for k in
                      ("indices","moving","color","question","source_group")),"changed more than one point")
    seq = list(range(48))
    Random(SEED).shuffle(seq)
    visited = set()
    for pos in seq:
        x,y = repeat[pos],paired[pos]
        key = x["image_path"]
        if key in visited:
            check(y["scene"]!=x["scene"] and all(x[k]==y[k] for k in ("question","expected","case_id",
                  "indices","color","moving","value_labels","source_group")),"mismatched dose")
        else:
            check(x==y,"first exposure changed")
        visited.add(key)
    check(len(visited)==32 and len({q["image_path"] for q in paired})==48,"wrong repetition")
    check(not {q["question"] for q in paired if q["task"]=="difference"} &
              {q["question"] for q in probe if q["task"]=="difference"},"shared comparison prompt")
    for first,second in ((paired,probe),(probe,paired)):
        visible = {v for r in first for v in r["values"]}
        check(not visible & {v for r in second if r["task"]=="difference" for v in r["operands"]},
              "endpoint visible in other split")


def audit(folder, counts):
    return dict(**counts, pixels=sha(folder/"pixels.json"), design=sha(Path(__file__)), font=load(PANEL/"audit.json")["font"],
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
    check(len(seen)==len(set(seen.values()))==96 and not previous.intersection(seen.values()),"image reuse")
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
        layout = Layout(r["template_family"],size,plot,step,TOP,r["value_labels"],step==20,bg)
        render(folder/r["image_path"],r["chart_type"],src,layout,r["values"],r["color"],font)
    for name,rows in arms.items():
        for row in rows:
            row["image_sha256"] = sha(folder/row["image_path"])
        (folder/(name+".jsonl")).write_bytes(lines(rows))
    from pixel_step_v17 import verify_pixels
    (folder/"pixels.json").write_bytes(encode(verify_pixels(folder,arms)))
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
