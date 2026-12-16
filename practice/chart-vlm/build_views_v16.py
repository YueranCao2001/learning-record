"""Fixed view versus switched value labels. No change to the training question or target."""
import argparse
from collections import Counter
from pathlib import Path
from random import Random

from build_dual_v15 import (COLORS, DAY, PANEL, P, SEED, V8, all_pairs, ask, catalog, chart, check,
                            encode, history as history15, lines, load, panel, read, sha)

ARMS = ("fixed","switch")
OLD = DAY/"dual-v15"
# Two distinct series within a block share the scale, gap, question, colour and category positions.
BLOCKS = (
    ("v3-bags",20,9,110,131), ("v3-journey",20,9,124,137),
    ("v3-cloth",20,10,92,102), ("v3-shift",20,10,105,113),
    ("v3-prints",10,7,53,67), ("v3-tasting",10,8,43,74),
    ("v3-bags",10,12,35,63), ("v3-journey",10,13,27,64),
)
# (high, difference): twelve series per tick interval. The probe is not a selection panel.
PROBE = {
    10: ((31,5),(35,6),(70,7),(48,8),(75,10),(60,11),
         (70,12),(71,13),(53,14),(73,15),(55,17),(68,18)),
    20: ((98,5),(103,7),(104,8),(142,9),(148,9),(130,10),
         (108,11),(112,12),(93,13),(107,15),(116,16),(114,18)),
}


def history():
    return history15()+[OLD/"data"/(k+".jsonl") for k in ("dual","repeat","probe")]


def setup():
    prior = [r for f in history() for r in read(f)]
    pairs = panel.historical_pairs(prior)
    seen = {tuple(r["values"]) for r in prior if "values" in r}
    co = pairs.union(*(all_pairs(row) for row in seen))
    targets = {(h,h-gap) for _,_,gap,x,y in BLOCKS for h in (x,y)}
    targets.update((h,h-gap) for items in PROBE.values() for h,gap in items)
    check(len(targets)==40 and not targets & co,"overlapping targets: "+str(sorted(targets & co)))
    return seen,pairs,targets,dict(prior_targets=len(pairs),prior_cooccurrences=len(co))


def design():
    seen,pairs,targets,stats = setup()
    rng = Random(161608)
    names = catalog()
    groups = list(names)
    arms = {k:[] for k in (*ARMS,"probe")}
    order = list(range(48))
    Random(SEED).shuffle(order)

    def fill(step,fixed):
        intended = all_pairs(fixed.values())
        for _ in range(50000):
            vals = rng.sample(range(step,8*step-5),5)
            for i,x in fixed.items():
                vals[i] = x
            if len(set(vals))!=5 or tuple(vals) in seen:
                continue
            shown = all_pairs(vals)
            if (shown & pairs or (shown & targets)!=intended or
                    any(a-b<4 for a,b in shown)):
                continue
            seen.add(tuple(vals))
            return vals
        raise ValueError("no distractors for "+str(fixed))

    for block,(group,step,gap,x,y) in enumerate(BLOCKS):
        hi,lo = rng.sample(range(5),2)
        for j,h in enumerate((x,y)):
            number = 2*block+j
            vals = fill(step,{hi:h,lo:h-gap})
            key = f"views-v16-train-{number+1:02d}"
            first = min((2*number,2*number+1),key=order.index)
            initial = bool((block+j)%2)
            for slot in range(2):
                ident = key+("-a" if slot==0 else "-b")
                for arm in ARMS:
                    labels = initial ^ (arm=="switch" and 2*number+slot!=first)
                    common = chart(key+("-labels" if labels else "-axis"),group,vals,step,COLORS[block//2%2],labels)
                    arms[arm].append(ask(common,ident,hi,lo))

    for j in range(16):
        step = 10 if j%4<2 else 20
        group = groups[3*(j%2)+(j//2)%3]
        labels = names[group][2]
        key = f"views-v16-review-{j+1:02d}"
        vals = fill(step,{})
        item = chart(key,group,vals,step,COLORS[(j+j//4)%2],j%8>=4)
        if j<8:
            i = (j+2)%5
            item.update(case_id=key,task="read",read_label=labels[i],expected=vals[i],
                        question=f"读图回答，{labels[i]}有多少{item['unit']}？")
        else:
            wording = ("写出图里数量最多的那一项的名称。","哪一项的数量最高？请用图中的原名作答。")
            item.update(case_id=key,task="highest",expected=labels[vals.index(max(vals))],
                        question=wording[(j%2+j//2)%2],unit=None,answer_type="label")
        for arm in ARMS:
            arms[arm].append(item.copy())

    for step,items in PROBE.items():
        for index,(h,gap) in enumerate(items):
            scene = 1+index+12*(step==20)
            hi,lo = rng.sample(range(5),2)
            vals = fill(step,{hi:h,lo:h-gap})
            group = groups[3*(index%2)+(index//2+1)%3]
            labels = names[group][2]
            for annotated in (False,True):
                key = f"views-v16-probe-{scene:02d}-"+("labels" if annotated else "axis")
                common = chart(key,group,vals,step,COLORS[index//2%2],annotated,"probe")
                common.update(scene=scene)
                arms["probe"].append(dict(ask(common,key+"-diff",hi,lo),role="diff"))
                for role,pos in (("high",hi),("low",lo)):
                    arms["probe"].append(dict(**common,case_id=key+"-"+role,role=role,task="read",
                                              expected=vals[pos],read_label=labels[pos],
                                              question=f"读图回答，{labels[pos]}有多少{common['unit']}？"))
    validate(arms)
    return arms,stats


def validate(arms):
    fixed,switch,probe = (arms[k] for k in (*ARMS,"probe"))
    for name,items in arms.items():
        check(len(items)==len({q["case_id"] for q in items})==(144 if name=="probe" else 48),"case count")
        for r in items:
            labels = catalog()[r["source_group"]][2]
            if r["task"]=="difference":
                i,j = r["indices"]
                x,y = r["values"][i],r["values"][j]
                check([x,y]==r["operands"] and r["expected"]==x-y>0 and
                      [labels[i],labels[j]]==r["operand_labels"],"comparison mismatch")
            elif r["task"]=="read":
                check(r["expected"]==r["values"][labels.index(r["read_label"])],"read mismatch")
            else:
                check(r["task"]=="highest" and r["expected"]==labels[r["values"].index(max(r["values"]))],
                      "highest mismatch")
    order = list(range(48))
    Random(SEED).shuffle(order)
    seen = set()
    for i in order:
        a,b = fixed[i],switch[i]
        series = tuple(a["values"])
        if series not in seen:
            check(a==b,"first exposure or review changed")
            seen.add(series)
        else:
            check({k for k in a if a[k]!=b[k]}=={"template_family","value_labels","image_path"},
                  "changed training content")
    check(len(seen)==32 and len({r["image_path"] for r in fixed})==32 and
          len({r["image_path"] for r in switch})==48,"repetition counts")
    def exposures(rows):
        return Counter((r["question"],r["expected"],r["value_labels"],r["tick_step"],r["color"])
                       for r in rows)
    check(exposures(fixed)==exposures(switch),"unbalanced conditions")
    for i in range(0,32,2):
        check(fixed[i]["image_path"]==fixed[i+1]["image_path"] and
              switch[i]["value_labels"]!=switch[i+1]["value_labels"],"exposure type")
    visible = set().union(*(all_pairs(v) for v in seen))
    check(not any(tuple(r["values"]) in seen or (r["task"]=="difference" and
              tuple(r["operands"]) in visible) for r in probe),"training overlap")
    for i in range(0,144,6):
        for a,b in zip(probe[i:i+3],probe[i+3:i+6],strict=True):
            check(not a["value_labels"] and b["value_labels"] and
                  {k for k in a if a[k]!=b[k]}=={"case_id","template_family","value_labels","image_path"},
                  "unpaired diagnostic")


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
