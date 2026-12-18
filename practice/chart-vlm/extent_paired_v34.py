"""Rerender the same v34 step-20 probes at 320. Diagnostic only, no model selection."""
import argparse
from pathlib import Path
import re

from build_paired_v34 import PLOT, SIZE, measure, ticks, y_at
from score_shift_v31 import delta
from transfer_layout_v19 import (REFERENCE, REF_SHA, archive, check, encode, lines, load,
                                 read, read_cases, read_run, sha)
from train_paired_v34 import development

TOP = 320
STEP = 20
ARMS = ("parent", "joint")


def select(rows):
    chosen = [r for r in rows if r["tick_step"] == STEP]
    check(len(chosen) == 48 and len({r["scene"] for r in chosen}) == 8, "probe scope")
    for k in range(0, 48, 6):
        batch = chosen[k:k+6]
        check([(r["view"], r["role"]) for r in batch] == [(v,t) for v in ("a","b")
              for t in ("diff","high","low")], "incomplete pair")
        check(all(r["scene"] == batch[0]["scene"] and r["top_tick"] == 240 and r["bins"] == 12
                  and r["values"] == batch[0]["values"] and r["value_labels"] is False and
                  max(r["values"]) < 240 and r["split"] == "diagnostic" for r in batch), "source drift")
    return chosen


def render(root, font=None):
    folder = root/"extent/data"
    src = root/"data/probe.jsonl"
    original = select(read(src))
    origin = load(root/"data/audit.json")
    check(origin["probe"] == sha(src), "wrong source")
    filename = "probe.jsonl"
    rows = [dict(q, top_tick=TOP, bins=TOP//STEP) for q in original]
    if font:
        import PIL
        from build_difference_v3 import GEOMETRY, SOURCES
        from build_release_data import Layout, get_font, render as draw
        check(not folder.exists() and sha(font) == origin["font"] and PIL.__version__ == "13.0.0", "environment")
        sources = {s.group:s for pool in SOURCES["train"].values() for s in pool}
        size, plot, bg, _ = GEOMETRY["train"]
        check((size,plot) == (SIZE,PLOT), "geometry drift")
        face = get_font(font,17)
        boxes = []
        for t in range(0,TOP+1,STEP):
            a,b,c,d = face.getbbox(str(t),anchor="rm")
            x,y = PLOT[0]-12, y_at(t,TOP)
            boxes.append([x+a,y+b,x+c,y+d])
        (folder/"images").mkdir(parents=True)
        (root/"extent/reference/images").mkdir(parents=True)
    else:
        saved = load(folder/"audit.json")
        boxes = saved["ticks"]["boxes"]
        previous = read(folder/filename)
    scale = ticks(STEP,TOP,boxes)
    check(scale["clearance"] > 0, "overlapping scale")
    marks = {}
    for i in range(0,48,6):
        paths = []
        for n in (i,i+3):
            q = rows[n]
            path = folder/q["image_path"]
            paths.append(path)
            if font:
                ref = root/"extent/reference"/q["image_path"]
                for output, top in ((ref,240), (path,TOP)):
                    layout = Layout(q["template_family"],size,plot,STEP,top,False,False,bg)
                    draw(output,q["chart_type"],sources[q["source_group"]],layout,q["values"],q["color"],font)
                check(sha(ref) == original[n]["image_sha256"], "reference rerender failed")
            digest = sha(path) if path.exists() else previous[n]["image_sha256"]
            check(re.fullmatch("[0-9a-f]{64}",digest) and digest != original[n]["image_sha256"], "image drift")
            for r in rows[n:n+3]:
                r["image_sha256"] = digest
        key = rows[i]["pair_id"]
        marks[key] = measure(paths,rows[i],bg) if font else saved["recoloured_pixels"][key]
        check(0 < marks[key] < SIZE[0]*SIZE[1], "mark count")
    check(len({q["image_sha256"] for q in rows}) == 16, "image reuse")
    audit = dict(scope="Same cases, images under separate roots. Only axis extent changes.",
                 source=sha(src), script=sha(Path(__file__)), font=origin["font"], pillow="13.0.0",
                 ticks=scale, recoloured_pixels=marks, original_images_rebuilt=16)
    archive(folder, {"audit.json":encode(audit), filename:lines(rows)}, not font)


def score(root, replay):
    dev = development(root,True)
    check(sha(REFERENCE) == REF_SHA, "reference drift")
    report = dict(scope="Post-hoc range sensitivity on eight paired scenes, in-range targets only.",
                  source=sha(root/"extent/data/audit.json"), script=sha(Path(__file__)), runs={}, arms={})
    before, after = root/"data/probe.jsonl", root/"extent/data/probe.jsonl"
    old, new = read_cases(before), read_cases(after)
    values = {k:dict(case_id=k, scene=q["scene"], role=q["role"], expected=q["expected"]) for k,q in new.items()}
    for arm in ARMS:
        records, stamp = {}, {}
        for name, folder, cases, manifest in (("short", root/"probe", old, before),
                                               ("tall", root/"extent", new, after)):
            got, layout, stamp[name] = read_run(folder/arm, cases, load(REFERENCE), dev["adapters"][arm], manifest)
            check(list(got) == list(cases), "unmatched cases")
            if name == "short":
                lengths = layout
            check(all(lengths[k] == layout[k] for k in new), "prompt length drift")
            records[name] = {k:got[k]["formatted"] for k in new}
        for k, row in values.items():
            row[arm] = {key:data[k] for key,data in records.items()}
        report["runs"][arm] = stamp
        groups = report["arms"][arm] = {}
        for label in ("diff", "read", "high", "low"):
            ids = [k for k,q in new.items() if q["role"] == label or label == "read" and q["role"] != "diff"]
            flags = [{k:data[k]["status"] == "correct" for k in ids} for data in records.values()]
            groups[label] = dict(top240=sum(flags[0].values()), top320=sum(flags[1].values()),
                                 transitions=delta(*flags), changed=sum(records["short"][k]["observed"] !=
                                 records["tall"][k]["observed"] for k in ids))
    archive(root/"scores",{"extent.json":encode(report),"extent.jsonl":lines(list(values.values()))},replay)
    for arm, scores in report["arms"].items():
        print(arm, [(k,v["top240"],v["top320"],v["changed"]) for k,v in scores.items()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--font", type=Path)
    actions.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    render(args.root,args.font)
    if not args.font:
        score(args.root,args.replay)
