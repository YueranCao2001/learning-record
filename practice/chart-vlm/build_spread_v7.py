"""Widen the training gaps while retaining step strata, replay weights and nuisance points."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import re

from build_balanced_v4 import FONT_SHA
from build_short_contrast import P, V3, check, lines, read, sha
from train_anchor_v4 import pool

DAY = P/"results/2026-12-16"
ORIGINAL = "1b1e7b3d9b961712bdf8b2cc93ec96995b664ccfe77bbc658dc1f9c7d89d6d44"
SHORT = {10: (1, 2, 3, 4, 4, 5, 6, 7), 20: (2, 4, 6, 8, 10, 12, 14, 16)}
FACTORS = ("wording", "color", "repeat")


def history():
    files = [P/"results/2026-12-08/release/train-manifest.jsonl"]
    files += [V3.parent/v/"data/train/manifest.jsonl" for v in ("v2","v3","v3-gap")]
    files += [V3.parent/v/"data/train"/(a+"-aux.jsonl") for v in ("v3","v3-gap")
              for a in ("operands","control")]
    files += [V3.parent/"v3-point-train/data"/f"{kind}-{i:02d}.jsonl"
              for kind in ("palette","distractor") for i in range(1,5)]
    files += [DAY/"contrast/data"/(v+".jsonl") for v in ("below","boundary","uniform","halves")]
    files += [DAY/v/"data/manifest.jsonl" for v in ("response-v4","motion-v5")]
    return files


def parents():
    rows = pool()
    check(sha256(lines(rows)).hexdigest() == ORIGINAL, "v4 training pool changed")
    return rows


def align(batch, step):
    # Reassign the original lows within each chart/step cell. Keeping a low unchanged
    # would reproduce an old image on the one-tick controls. Preserve the midpoint
    # indicator where possible, then minimize total absolute displacement.
    check(len(batch) == 8, "scene count")
    old = [r["operands"][1] for r in batch]
    fixed = [set(r["values"])-set(r["operands"]) for r in batch]
    allowed = [{x for x in old if x != lo and not {x,x+step} & other}
               for lo, other in zip(old,fixed)]

    def valid(values, options):
        return (v for v in permutations(values) if all(x in ok for x,ok in zip(v,options)))

    def low_cost(values):
        changed = sum((x % step == step//2) != (y % step == step//2) for x,y in zip(values,old))
        return changed, sum(abs(x-y) for x,y in zip(values,old)), values

    lows = min(valid(old,allowed), key=low_cost)
    blocks = [[i for i,r in enumerate(batch) if r[field] == batch[0][field]] for field in FACTORS]
    check(all(len(b) == 4 for b in blocks), "unbalanced original blocks")

    def assign(values, center):
        # Keep the mean gap in both levels of each factor, then minimize high-point drift.
        choices = [{g for g in values if lo+g not in other and lo+g < 8*step}
                   for lo,other in zip(lows,fixed)]
        balanced = (v for v in valid(values,choices)
                    if all(sum(v[i] for i in b) == 4*center for b in blocks))
        return min(balanced, key=lambda v: (sum(abs(x+g-y-center) for x,y,g in zip(lows,old,v)),v))

    short = assign(SHORT[step], step//2-1)
    wide = assign(tuple(2*step + d*step//10 for d in (-7,-5,-3,-1,1,3,5,7)), 2*step)
    return {r["scene"]:(lo,s,w) for r,lo,s,w in zip(batch,lows,short,wide,strict=True)}


@lru_cache(maxsize=1)
def assignment():
    roots = parents()[:128:4]
    plan = {}
    for chart in ("bar","line"):
        for step in (10,20):
            plan.update(align([r for r in roots if r["chart_type"]==chart and r["tick_step"]==step],step))
    check(len(plan)==32, "missing scenes")
    return plan


def design():
    rows = parents()
    plan = assignment()
    for r in rows[:128]:
        # Original and replay are shallow copies in train_follow_v4.samples.
        r["values"] = r["values"].copy()
        hi,lo = [r["values"].index(n) for n in r["operands"]]
        step = r["tick_step"]
        low,short,wide = plan[r["scene"]]
        gap = {step//2-1:short,step:step,2*step:wide}[r["expected"]]
        r["values"][hi],r["values"][lo] = low+gap,low
        r.update(expected=gap,operands=[low+gap,low])
        r.pop("image_sha256")
    return rows


def histogram(rows):
    return {str(k):v for k,v in sorted(Counter(r["expected"] for r in rows).items())}


def verify(rows):
    old = parents()
    expected = design()
    check(len(rows)==200 and lines(rows[128:])==lines(old[128:]), "anchor drift")
    paths = {}
    moved = 0
    for i,(row,ref) in enumerate(zip(rows[:128],expected[:128])):
        digest = row.get("image_sha256","")
        check(re.fullmatch("[0-9a-f]{64}",digest) and paths.setdefault(row["image_path"],digest)==digest,
              "image digest or replay drift")
        check(lines([row])==lines([dict(**ref,image_sha256=digest)]), "training row drift")
        step = row["tick_step"]
        check(len(set(row["values"]))==5 and 0<min(row["values"])<max(row["values"])<8*step, "chart bounds")
        if i%4==0:
            moved += (old[i]["operands"][1]%step==step//2) != (row["operands"][1]%step==step//2)
    series = {tuple(r["values"]) for r in rows[:128]}
    check(len(paths)==len(set(paths.values()))==len(series)==96, "unexpected reuse")
    files = history()
    previous = [r for f in files for r in read(f)]
    check(all(r["split"]=="train" for r in previous), "non-training record")
    check(not series.intersection(tuple(r["values"]) for r in previous if "values" in r), "prior sequence")
    check(not set(paths.values()).intersection(r["image_sha256"] for r in previous), "prior image")
    return dict(parent=ORIGINAL, rows=200, anchors=72, scenes=32, new_images=len(paths),
                midpoint_status_changes=moved, changed_answers=sum(x["expected"]!=y["expected"]
                for x,y in zip(old,rows)), before=histogram(old[:128]), after=histogram(rows[:128]),
                history={f.relative_to(P).as_posix():sha(f) for f in files},
                series_compared=sum("values" in r for r in previous), images_compared=len(previous),
                manifest=sha256(lines(rows)).hexdigest(), script=sha(Path(__file__)), font=FONT_SHA,
                renderer=sha(P/"build_release_data.py"), sources=sha(P/"build_difference_v3.py"))


def generate(folder,font):
    from build_difference_v3 import GEOMETRY,SOURCES
    from build_release_data import Layout,render
    import PIL
    check(sha(font)==FONT_SHA,"wrong rendering font")
    sources = {s.group:s for group in SOURCES["train"].values() for s in group}
    size,plot,bg,_ = GEOMETRY["train"]
    (folder/"images").mkdir(parents=True,exist_ok=False)
    rows = design()
    for r in rows:
        src = sources[r["source_group"]]
        if "scene" in r:
            check([r["values"][src.labels.index(label)] for label in r["operand_labels"]]==r["operands"],
                  "operand mismatch")
        path = folder/r["image_path"]
        if not path.exists():
            step = r["tick_step"]
            layout = Layout(r["template_family"],size,plot,step,8*step,r["value_labels"],step==20,bg)
            render(path,r["chart_type"],src,layout,r["values"],r["color"],font)
        digest = sha(path)
        check(r.setdefault("image_sha256",digest)==digest,"anchor drift")
    audit = verify(rows)
    audit["pillow"] = PIL.__version__
    (folder/"manifest.jsonl").write_bytes(lines(rows))
    (folder/"audit.json").write_bytes((json.dumps(audit,indent=2)+"\n").encode())


def replay(folder):
    data = folder/"manifest.jsonl"
    rows = read(data)
    report = verify(rows)
    audit = json.loads((folder/"audit.json").read_bytes())
    check(sha(data)==report["manifest"] and all(audit[k]==v for k,v in report.items()), "audit changed")
    if (folder/"images").exists():
        check(all(sha(folder/r["image_path"])==r["image_sha256"] for r in rows), "changed image")
    return audit


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--font",type=Path)
    args = parser.parse_args()
    if args.font:
        args.root.mkdir(parents=True,exist_ok=False)
        for part in ("data","rebuild"):
            generate(args.root/part,args.font)
        check(replay(args.root/"data")==replay(args.root/"rebuild"),"render drift")
    print(replay(args.root/"data")["manifest"])
