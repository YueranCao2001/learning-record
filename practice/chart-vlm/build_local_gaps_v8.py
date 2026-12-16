"""Paired short-gap support change from v7. Only the high point may move."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from build_spread_v7 import DAY, FACTORS, FONT_SHA, P, check, history, histogram, lines, read, sha

SOURCE = DAY/"spread-v7/data/manifest.jsonl"
PARENT = "7f9513328e8cad3eb7d8977203ffd49a8ed33b4765133284ec62f1f0bd38aba1"
# Same mapping in both chart types. Preserve 10-step controls and all gaps >= one tick.
# Of the eight 20-step gaps five change, each by at most two. Each half-step
# neighbor occurs on one distinct chart per group, independently of replay.
REMAP = {4:3, 6:8, 8:9, 12:11, 16:15}


def parents():
    check(sha(SOURCE)==PARENT, "changed v7 manifest")
    rows = read(SOURCE)
    check(len(rows)==200 and all(r["split"]=="train" for r in rows), "training inputs")
    return rows


def short(r):
    return "scene" in r and r["expected"]<r["tick_step"]


def design():
    rows = parents()
    for row in rows:
        if not short(row) or row["tick_step"]!=20 or row["expected"] not in REMAP:
            continue
        high,low = row["operands"]
        index = row["values"].index(high)
        gap = REMAP[row["expected"]]
        row["values"][index] = low+gap
        check(len(set(row["values"]))==5 and 0<min(row["values"])<max(row["values"])<160, "chart bounds")
        row.update(operands=[low+gap,low],expected=gap)
        row.pop("image_sha256")
    return rows


def support(rows):
    images = {}
    for row in rows:
        check(images.setdefault(row["image_sha256"],row)["expected"]==row["expected"], "conflicting targets")
    unique = list(images.values())
    step = rows[0]["tick_step"]
    check(len(rows)==16 and len(unique)==8, "short support size")
    check(all(row["tick_step"]==step for row in rows), "mixed steps")
    weighted,distinct = histogram(rows),histogram(unique)
    check(weighted=={k:2*n for k,n in distinct.items()}, "image weights")
    return dict(rows=weighted, unique_images=distinct, mean=sum(r["expected"] for r in unique)/8,
                odd_images=sum(r["expected"]%2 for r in unique),
                even_images=sum(r["expected"]%2==0 for r in unique),
                around_half=[distinct.get(str(step//2+i),0) for i in (-1,0,1)])


def strata(rows):
    stats = {}
    for chart in ("bar","line"):
        for step in (10,20):
            bucket = [r for r in rows if short(r) and r["chart_type"]==chart and r["tick_step"]==step]
            stats[f"{chart}-{step}"] = support(bucket)
            for field in FACTORS:
                levels = {r[field] for r in bucket}
                check(len(levels)==2, "factor levels")
                for level in levels:
                    gaps = [r["expected"] for r in bucket if r[field]==level]
                    check(len(gaps)==8 and sum(gaps)==8*(step//2-1), "factor means")
    return stats


def verify(rows):
    old = parents()
    files = history()+[SOURCE]
    all_old = [r for f in files for r in read(f)]
    check(all(r["split"]=="train" for r in all_old), "non-training history")
    prior_series = {tuple(r["values"]) for r in all_old if "values" in r}
    prior_images = {r["image_sha256"] for r in all_old}
    paths, changed = {}, []
    check(len(rows)==200, "row count")
    for r,ref,before in zip(rows,design(),old,strict=True):
        digest = r.get("image_sha256","")
        check(re.fullmatch("[0-9a-f]{64}",digest) and
              paths.setdefault(r["image_path"],digest)==digest, "image digest or replay drift")
        if "image_sha256" not in ref:
            check(digest not in prior_images and tuple(ref["values"]) not in prior_series, "old image or series")
            ref["image_sha256"] = digest
            changed.append(dict(case_id=r["case_id"], scene=ref["scene"], before=before["expected"],
                                after=ref["expected"], low=ref["operands"][1]))
        check(lines([r])==lines([ref]), "row drift")
    check(len(paths)==len(set(paths.values()))==168 and len({tuple(r["values"]) for r in rows[:128]})==96,
          "unexpected reuse")
    check(len(changed)==20 and len({x["scene"] for x in changed})==10, "changed scope")
    digits = [sum(len(str(r["expected"])) for r in data[:128]) for data in (old,rows)]
    check(digits[0]==digits[1], "digit count drift")
    before,after = strata(old),strata(rows)
    for key,s in after.items():
        check(s["odd_images"]==s["even_images"]==4 and min(s["around_half"])>=1, "coverage")
        check(s["mean"]==before[key]["mean"], "changed mean")
    return dict(parent=PARENT, manifest=sha256(lines(rows)).hexdigest(), rows=len(rows), short_rows=64,
                changed_rows=len(changed), changed_images=10, unchanged_images=158,
                before=before, after=after, changed=changed, contrast_digits=digits[1],
                before_histogram=histogram(old[:128]), after_histogram=histogram(rows[:128]),
                files={f.relative_to(P).as_posix():sha(f) for f in files},
                unique_prior_series=len(prior_series), unique_prior_images=len(prior_images),
                script=sha(Path(__file__)), font=FONT_SHA, renderer=sha(P/"build_release_data.py"),
                sources=sha(P/"build_difference_v3.py"), helpers=sha(P/"build_spread_v7.py"))


def generate(folder,font):
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render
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
        check(r.setdefault("image_sha256",digest)==digest,"unchanged image drift")
    audit = verify(rows)
    audit["pillow"] = PIL.__version__
    (folder/"manifest.jsonl").write_bytes(lines(rows))
    (folder/"audit.json").write_bytes((json.dumps(audit,indent=2)+"\n").encode())


def replay(folder):
    data = folder/"manifest.jsonl"
    rows = read(data)
    report = verify(rows)
    saved = json.loads((folder/"audit.json").read_bytes())
    check(sha(data)==report["manifest"] and all(saved[k]==v for k,v in report.items()), "audit changed")
    if (folder/"images").exists():
        check(all(sha(folder/r["image_path"])==r["image_sha256"] for r in rows), "changed image")
    return saved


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
