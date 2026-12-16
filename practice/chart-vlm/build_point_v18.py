"""Paired read or difference supervision on identical charts, with 1 and 5 unit probes."""
import argparse
from collections import Counter
from pathlib import Path
from random import Random

from build_step_v17 import (COLORS,DAY,PANEL,P,SEED,V8,all_pairs,ask,catalog,chart,check,encode,
                            history as history17,lines,load,panel,read,sha)

ARMS = ("difference","point")
TOP = 160


def history():
    return history17()+[DAY/"step-v17"/f for f in ("data/repeat.jsonl","data/paired.jsonl",
                                                    "data/probe.jsonl","shift/data/manifest.jsonl")]


def residue_plan(probe):
    # Each residue pair has exactly one predecessor, including when shifting by five.
    cells = [(x,y) for x in range(4) for y in range(4)]
    if not probe:
        cells += [(0,0),(1,0),(1,3),(2,3),(2,2),(3,2),(3,1),(0,1)]
    active = (0,1) if probe else (0,2)
    return [(x,y,"high" if (x-y)%4 in active else "low") for x,y in cells]


def operands(h,l,move,d):
    return (h+d,l) if move=="high" else (h,l-d)


def design():
    prior = [r for f in history() for r in read(f)]
    pairs = panel.historical_pairs(prior)
    seen = {tuple(r["values"]) for r in prior if "values" in r}
    co = pairs.union(*(all_pairs(row) for row in seen))
    rng = Random(181608)
    names = catalog()
    groups = list(names)
    arms = {a:[] for a in (*ARMS,"probe")}
    occupied,targets,plans = set(co),set(),[]
    # Select both panels before drawing any unrelated point. Never choose by model output.
    for split in ("probe","train"):
        probe = split=="probe"
        strata = residue_plan(probe)
        rng.shuffle(strata)
        offsets = (0,1,5) if probe else (0,1)
        bins = {m:[x for x in range(4) for _ in range(len(strata)//8)] for m in ("high","low")}
        for x in bins.values():
            rng.shuffle(x)
        for i,(a,b,m) in enumerate(strata):
            pos = bins[m].pop()
            choices = []
            for h in range(48+a,134 if pos>=2 else 144,4):
                for l in range((40 if pos<=1 else 32)+b,h-9,4):
                    if h-l>41:
                        continue
                    selected = {operands(h,l,m,d) for d in offsets}
                    if occupied & selected:
                        continue
                    choices.append((h,l,selected))
            check(choices,"no disjoint candidates")
            h,l,selected = rng.choice(choices)
            occupied.update(selected)
            targets.update(selected)
            # Two chart types per rank and movement in the probe.
            typ = sum(1 for q in plans if q[0]==split and q[3]==m and q[4]==pos)%2
            plans.append((split,h,l,m,pos,typ,offsets))
    check(len(targets)==96 and not targets & co,"repeated target pair")

    def context(h,l,pos,hi,lo,move,offsets):
        for _ in range(30000):
            # Exactly pos distractors above the high point. No ranks cross in any intervention.
            other = rng.sample(range(h+max(offsets)+4,157),pos)
            other += rng.sample(range(8,l-max(offsets)-3),3-pos)
            rng.shuffle(other)
            variants = {}
            for d in offsets:
                x,y = operands(h,l,move,d)
                values = list(other)
                for index,value in sorted(((hi,x),(lo,y))):
                    values.insert(index,value)
                shown = all_pairs(values)
                if (tuple(values) in seen or shown & pairs or shown & targets!={(x,y)}
                        or min(a-b for a,b in shown)<4):
                    break
                variants[d] = values
            else:
                seen.update(tuple(v) for v in variants.values())
                return variants
        raise ValueError(f"no background for {h},{l},{pos}")

    def reading(common,key,role,index):
        label = names[common["source_group"]][2][index]
        return dict(**common,case_id=key,task="read",read_label=label,role=role,
                    expected=common["values"][index],question=f"读图回答，{label}有多少{common['unit']}？")

    # Reserve requested labels per category vocabulary for the probe.
    positions = {}
    for group in groups:
        order = rng.sample(range(5),5)
        positions[group] = dict(probe=order[:2],train=order[2:])
    counts = Counter()
    per_kind = Counter()
    for split,h,l,m,pos,typ,offsets in plans:
        counts[split] += 1
        num = counts[split]
        count = per_kind[split,typ]
        group = groups[3*typ+count%3]
        per_kind[split,typ] += 1
        active = positions[group][split]
        moving = active[(count//3)%len(active)]
        fixed = rng.choice([k for k in range(5) if k!=moving])
        hi,lo = (moving,fixed) if m=="high" else (fixed,moving)
        # Keep full comparison prompts disjoint even if the queried endpoint changes sides.
        prior_prompts = {(r["source_group"],tuple(r["indices"])) for r in arms["probe"] if r["task"]=="difference"}
        if split=="train" and (group,(hi,lo)) in prior_prompts:
            fixed = next(j for j in range(5) if j!=moving and
                         (group,(moving,j) if m=="high" else (j,moving)) not in prior_prompts)
            hi,lo = (moving,fixed) if m=="high" else (fixed,moving)
        variants = context(h,l,pos,hi,lo,m,offsets)
        for d,values in variants.items():
            key = f"point-v18-{split}-{num:02d}-{d}"
            item = chart(key,group,values,20,COLORS[count%2],False,split)
            item.update(scene=num,offset=d,moving=m,top_tick=TOP,gap=h-l+d,high_rank=pos+1)
            diff = dict(ask(item,key if split=="train" else key+"-diff",hi,lo),role="diff")
            if split=="train":
                arms["difference"].append(diff)
                arms["point"].append(reading(item,key,m,moving))
            else:
                arms["probe"].extend((diff,reading(item,key+"-high","high",hi),
                                      reading(item,key+"-low","low",lo)))

    # Identical rehearsal rows: eight stationary reads on other charts and eight maxima.
    for j in range(16):
        group = groups[3*(j%2)+(j//2)%3]
        key = f"point-v18-review-{j+1:02d}"
        for _ in range(30000):
            vals = rng.sample(range(16,155),5)
            shown = all_pairs(vals)
            if tuple(vals) not in seen and not shown & (targets|pairs) and min(h-l for h,l in shown)>=4:
                break
        else:
            raise ValueError("review exhausted")
        seen.add(tuple(vals))
        item = chart(key,group,vals,20,COLORS[(j+j//4)%2],j%8>=4)
        item.update(top_tick=TOP)
        if j<8:
            item = reading(item,key,"review",positions[group]["train"][j%3])
        else:
            labels = names[group][2]
            prompts = ("写出图里数量最多的那一项的名称。","哪一项的数量最高？请用图中的原名作答。")
            item.update(case_id=key,task="highest",expected=labels[vals.index(max(vals))],
                        question=prompts[(j%2+j//2)%2],unit=None,answer_type="label")
        for arm in ARMS:
            arms[arm].append(item.copy())
    validate(arms)
    return arms,dict(prior_targets=len(pairs),prior_cooccurrences=len(co),target_pairs=len(targets))


def validate(arms):
    a,b,probe = (arms[k] for k in (*ARMS,"probe"))
    for name,items in arms.items():
        check(len(items)==len({q["case_id"] for q in items})==(144 if name=="probe" else 64),"coverage")
        for q in items:
            labels = catalog()[q["source_group"]][2]
            if q["task"]=="read":
                check(q["values"][labels.index(q["read_label"])]==q["expected"],"incorrect read")
            elif q["task"]=="highest":
                check(labels[q["values"].index(max(q["values"]))]==q["expected"],"maximum")
            else:
                i,j = q["indices"]
                h,l = q["values"][i],q["values"][j]
                check(q["task"]=="difference" and [h,l]==q["operands"] and h-l==q["gap"]==q["expected"]
                      and q["operand_labels"]==[labels[i],labels[j]],"difference target")
                ranks = [sorted(q["values"],reverse=True).index(x)+1 for x in (h,l)]
                check(ranks==[q["high_rank"],q["high_rank"]+1],"rank changed")
    check(a[48:]==b[48:],"review drift")
    for x,y in zip(a[:48],b[:48],strict=True):
        check(all(x[k]==y[k] for k in ("case_id","values","image_path","source_group","color","scene",
                                        "moving","offset","gap","tick_step","top_tick")),"unmatched training")
        index = int(x["moving"]=="low")
        check(y["task"]=="read" and y["role"]==x["moving"] and y["read_label"]==x["operand_labels"][index]
              and y["expected"]==x["operands"][index],"wrong endpoint")
    for rows,n,offsets in ((a,24,(0,1)),(probe,16,(0,1,5))):
        qs = [q for q in rows if q["task"]=="difference"]
        by_id = {(q["scene"],q["offset"]):q for q in qs}
        check(len(qs)==len(by_id)==n*len(offsets),"scene count")
        for offset in offsets:
            variant = [by_id[i,offset] for i in range(1,n+1)]
            check(Counter(q["high_rank"] for q in variant)=={j:n//4 for j in range(1,5)},"rank count")
            check(Counter(q["moving"] for q in variant)=={"high":n//2,"low":n//2},"moving count")
            residues = Counter(tuple(x%4 for x in q["operands"]) for q in variant)
            if offset==0:
                origin = residues
            check(residues==origin and len(residues)==16,"residue imbalance")
            for q in variant:
                old = by_id[q["scene"],0]
                high,low = old["indices"]
                v = old["values"].copy()
                if old["moving"]=="high":
                    v[high] += offset
                else:
                    v[low] -= offset
                check(not q["value_labels"] and q["values"]==v and q["gap"]==old["gap"]+offset and
                      all(q[k]==old[k] for k in ("question","indices","moving","tick_step","top_tick","color",
                                                   "source_group","chart_type")),"intervention")
    train_prompts = {q["question"] for q in a+b}
    check(not train_prompts & {q["question"] for q in probe if q["role"] in ("diff",q["moving"])},
          "prompt reuse")
    for left,right in ((a,probe),(probe,a)):
        visible = set().union(*(all_pairs(q["values"]) for q in left))
        check(not visible & {tuple(q["operands"]) for q in right if q["task"]=="difference"},"panel overlap")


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
    check(len(seen)==len(set(seen.values()))==112 and not previous.intersection(seen.values()),"image reuse")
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
    from pixel_point_v18 import verify_pixels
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
