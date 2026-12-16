"""Paired 2x2 rehearsal experiment. A switch changes two questions per pair, never the pixels."""
import argparse
from collections import Counter
from pathlib import Path
from random import Random
from shutil import copyfile

import build_panel_v12 as panel
from build_halfstep_v8 import check_overlap
from train_mixed_v11 import P, DAY, V3, catalog, check, encode, lines, read, sha, load, design as old_design

ARMS = {"control": (), "ten": (10,), "twenty": (20,), "both": (10,20)}
# high, alternated low positions, small gaps, large gaps for suffixes a and b.
SWAPS = {
    26: (1, (3,0), (3,8), (12,17)),
    32: (3, (1,4), (13,16), (23,26)),
    34: (2, (0,3), (17,11), (27,21)),
    40: (0, (2,4), (6,5), (15,14)),
}
# The eight shared labelled requests include five small gaps.
FIXED = {28:(7,13),30:(14,28),36:(12,18),38:(4,16)}
SIZES = dict(control=5,ten=9,twenty=9,both=13)
PANEL = DAY/"panel-v12/data"


def histories():
    return list(dict.fromkeys([*panel.history(), DAY/"mixed-v11/data/manifest.jsonl",
                               DAY/"panel-v11/data/combined.jsonl", PANEL/panel.MANIFEST]))


def make_series(step, positions, gaps, pairs, series, rng):
    # Draw from training ranges. Reject all previously targeted pairs, including the alternate arm.
    for _ in range(5000):
        high = rng.randrange(4*step, 7*step)
        chosen = [high, *(high-gap for gap in gaps)]
        target = {(high,x) for x in chosen[1:]}
        if any(n % step == 0 for n in chosen) or pairs.intersection(target):
            continue
        spare = iter(rng.sample([x for x in range(step, 8*step) if x not in chosen],5-len(chosen)))
        values = [chosen[positions.index(i)] if i in positions else next(spare) for i in range(5)]
        if tuple(values) in series:
            continue
        pairs.update(target)
        series.add(tuple(values))
        return values
    raise ValueError("no admissible training series")


def validate(arms):
    ref = arms["control"]
    for arm, rows in arms.items():
        check(len(rows)==len({r["case_id"] for r in rows})==32, "training count")
        labelled = [r for r in rows if r["value_labels"]]
        check(len(labelled)==len({tuple(r["operands"]) for r in labelled})==
              len({tuple(r["values"]) for r in labelled})==16, "duplicate series or target")
        check(sum(r["expected"] < r["tick_step"] for r in labelled)==SIZES[arm], "short count")
        check(Counter(r["question"] for r in ref)==Counter(r["question"] for r in rows), "question mix")
        changing = 0
        for a,b in zip(ref,rows,strict=True):
            if not a["value_labels"]:
                check(a==b and b["task"]=="read", "read changed")
                continue
            x,y = b["indices"]
            h,l = b["values"][x],b["values"][y]
            check(b["operands"]==[h,l] and h-l==b["expected"]>0, "incorrect answer")
            fields = {k for k in a if a[k]!=b[k]}
            if fields:
                check(fields == {"indices","operand_labels","operands","expected","question"}
                      and x==a["indices"][0] and b["tick_step"] in ARMS[arm]
                      and b["expected"]<b["tick_step"]<=a["expected"], "not an isolated switch")
                changing += 1
        check(changing==4*len(ARMS[arm]), "switch count")


def design():
    panel.verify(PANEL)
    historic = [r for path in histories() for r in read(path)]
    pairs = panel.historical_pairs(historic)
    series = {tuple(r["values"]) for r in historic if isinstance(r.get("values"),list)}
    rng = Random(121608)
    names = catalog()
    original = [r for r in read(V3/"data/train/manifest.jsonl") if r["task"]=="read"]
    arms = {k:[] for k in ARMS}
    for src in original:
        if not src["value_labels"]:
            for rows in arms.values():
                rows.append(src.copy())
            continue
        n = int(src["pair_id"].split("-")[-1])
        suffix = src["case_id"][-1]
        j = "ab".index(suffix)
        step = src["tick_step"]
        if n in SWAPS:
            high,lows,small,big = SWAPS[n]
            positions = [high,lows[j],lows[1-j]]
            gaps = (small[j],big[j])
        else:
            positions = rng.sample(range(5),2)
            gaps = (FIXED[n][j],)
        vals = make_series(step, positions, gaps, pairs, series, rng)
        labels = names[src["source_group"]][2]
        key = f"density-v12-{n}-{suffix}"
        common = {k:src[k] for k in ("split","chart_type","source_group","template_family","color",
                                      "tick_step","unit","value_labels","answer_type")}
        common.update(case_id=key,image_path="images/"+key+".png",values=vals,task="difference")
        for arm, switches in ARMS.items():
            high = positions[0]
            low = positions[1 if n in FIXED or step in switches else 2]
            a,b = labels[high],labels[low]
            arms[arm].append(dict(**common,indices=[high,low],operand_labels=[a,b],
                                  operands=[vals[high],vals[low]],expected=vals[high]-vals[low],
                                  question=f"读图计算，{a}比{b}多多少{src['unit']}？"))
    validate(arms)
    return arms


def audit(folder):
    _,old,parent,_ = old_design()
    return dict(scope="16 fixed reads, 16 new labelled comparisons. Only both can advance.",
                design=sha(Path(__file__)), sources={p.relative_to(P).as_posix():sha(p) for p in histories()},
                font=load(PANEL/"audit.json")["font"], parent=parent["artifact_sha256"],
                original=old["original"], manifests={k:sha(folder/(k+".jsonl")) for k in ARMS},
                short=SIZES, switches=SWAPS, fixed=FIXED)


def verify(folder, images=False):
    arms = design()
    seen = {}
    for k,rows in arms.items():
        path = folder/(k+".jsonl")
        data = read(path)
        for a,b in zip(rows,data,strict=True):
            name = a["image_path"]
            if a["value_labels"]:
                a["image_sha256"] = b["image_sha256"]
            check(seen.setdefault(name,a["image_sha256"])==a["image_sha256"], "arm pixels differ")
        check(path.read_bytes()==lines(rows), "manifest drift "+k)
    check(len(seen)==len(set(seen.values()))==32, "image reuse")
    check_overlap([r for r in arms["control"] if r["value_labels"]],histories())
    if images:
        for name,digest in seen.items():
            check(sha(folder/name)==digest,"changed image "+name)
    info = audit(folder)
    check((folder/"audit.json").read_bytes()==encode(info), "training audit drift")
    return arms,info


def build(folder,reads,font):
    from build_difference_v3 import GEOMETRY,SOURCES
    from build_release_data import Layout,render
    arms = design()
    check(sha(font)==load(PANEL/"audit.json")["font"],"wrong font")
    check(sha(reads/"manifest.jsonl")==old_design()[1]["original"],"wrong source")
    size,plot,bg,palette = GEOMETRY["train"]
    sources = {src.group:src for pool in SOURCES["train"].values() for src in pool}
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for i,r in enumerate(arms["control"]):
        path = folder/r["image_path"]
        if not r["value_labels"]:
            copyfile(reads/r["image_path"],path)
            continue
        src = sources[r["source_group"]]
        step = r["tick_step"]
        check(src.unit==r["unit"] and r["color"] in palette,"source mismatch")
        layout = Layout(r["template_family"],size,plot,step,8*step,True,step==20,bg)
        render(path,r["chart_type"],src,layout,r["values"],r["color"],font)
        for rows in arms.values():
            rows[i]["image_sha256"] = sha(path)
    for arm,rows in arms.items():
        (folder/(arm+".jsonl")).write_bytes(lines(rows))
    (folder/"audit.json").write_bytes(encode(audit(folder)))
    return verify(folder,True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--font",type=Path)
    parser.add_argument("--reads",type=Path)
    a = parser.parse_args()
    if a.font and a.reads:
        check(not a.root.exists(),"choose a new path")
        check(build(a.root/"data",a.reads,a.font)==build(a.root/"rebuild",a.reads,a.font),"render drift")
    elif a.font or a.reads:
        parser.error("build with --reads and --font")
    print(verify(a.root/"data")[1]["manifests"])
