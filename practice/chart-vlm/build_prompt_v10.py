"""Two frozen panels for a within-image comparison of two difference prompts."""
import argparse
from pathlib import Path

from build_offset import encode
from build_operand_v9 import history as earlier, prompts
from build_halfstep_v8 import check_overlap
from build_transfer_v6 import DAY, P, check, design as templates, lines, read, sha
from score_response_v4 import load

# Template, lows in A/B, values at the three other positions.
SCENES = (
    (0, (43, 49), (24, 0, 0, 73, 36)),
    (2, (58, 62), (0, 31, 45, 0, 76)),
    (6, (63, 71), (0, 37, 54, 19, 0)),
    (8, (69, 72), (0, 24, 46, 59, 0)),
    (1, (67, 75), (0, 48, 126, 32, 0)),
    (5, (88, 94), (0, 56, 79, 0, 133)),
    (7, (114, 121), (0, 47, 94, 0, 146)),
    (10, (132, 138), (71, 41, 0, 107, 0)),
)
MANIFEST = "combined.jsonl"


def history():
    return earlier() + [DAY/"panel-v9/data/visual.jsonl"]


def questions(high, low, unit):
    return {"compare": f"请算出「{high}」比「{low}」多出的数量，单位为{unit}。",
            "subtract": f"请算出「{high}」减去「{low}」的差值，单位为{unit}。"}


def design():
    original, _ = templates()
    result = []
    for b, batch in enumerate("AB"):
        for i, (which, lows, others) in enumerate(SCENES, 1):
            ref = original[2*which]
            hi, lo = ref["indices"]
            step, low = ref["tick_step"], lows[b]
            check(others[hi] == others[lo] == 0 and low % step, "position or low")
            for offset, tag in ((-1, "m"), (0, "c"), (1, "p")):
                series = f"prompt-v10-{batch}-{i:02d}-{tag}"
                gap = step//2 + offset
                values = list(others)
                values[hi], values[lo] = low + gap, low
                check(len(set(values)) == 5 and min(values) > 0 and max(values) < 8*step, "chart range")
                qs = questions(*ref["operand_labels"], ref["unit"])
                check(qs["compare"] == prompts(*ref["operand_labels"], ref["unit"], 0, 0)[0], "control drift")
                for j, suffix in enumerate(("a", "b")):
                    key = series+"-"+suffix
                    row = {**original[2*which+j], "series_id":series, "pair_id":series,
                           "image_id":key, "image_path":"images/"+key+".png", "scene":i,
                           "batch":batch, "offset":offset, "values":values, "gap_kind":"short",
                           "operands":[values[hi], low], "expected":gap}
                    # Reverse presentation order in B, balance within each view and tick.
                    for kind in (list(qs) if (i+b+offset) % 2 else list(reversed(qs))):
                        result.append({**row, "question":qs[kind], "case_id":key+"-"+kind, "condition":kind})
    return result


def metadata(folder):
    return dict(scope="Frozen training-source prompt diagnostic only. No release or selection.",
                design=sha(Path(__file__)), templates=sha(P/"build_transfer_v6.py"),
                control=sha(P/"build_operand_v9.py"), renderer=sha(P/"build_release_data.py"),
                catalog=sha(P/"build_difference_v3.py"),
                history={f.relative_to(P).as_posix():sha(f) for f in history()},
                manifest=sha(folder/MANIFEST))


def verify(folder):
    expected = design()
    rows = read(folder/MANIFEST)
    images = {r["image_path"]:r["image_sha256"] for r in rows}
    check(len(rows) == len({r["case_id"] for r in rows}) == 192, "request count")
    check(len(set(images.values())) == len(images) == 96, "image count")
    for r in expected:
        r["image_sha256"] = images[r["image_path"]]
        if (folder/"images").exists():
            check(sha(folder/r["image_path"]) == r["image_sha256"], "changed pixels")
    check((folder/MANIFEST).read_bytes() == lines(expected), "changed cases")
    prior = {tuple(r["operands"]) for f in history() for r in read(f) if isinstance(r.get("operands"),list)}
    pairs = {tuple(r["operands"]) for r in rows}
    check(len(pairs) == 48 and not pairs.intersection(prior), "overlapping operand pair")
    check(len({tuple(r["values"]) for r in rows}) == 48, "duplicate series")
    check_overlap(rows,history())
    info = load(folder/"audit.json")
    check(all(info[k] == v for k,v in metadata(folder).items()), "audit drift")
    return info


def generate(folder,font):
    import PIL
    from build_difference_v3 import GEOMETRY,SOURCES
    from build_release_data import Layout,render
    size,plot,bg,palette = GEOMETRY["train"]
    sources = {src.group:src for pool in SOURCES["train"].values() for src in pool}
    visual = design()
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for r in visual[::2]:
        src = sources[r["source_group"]]
        check([src.labels[k] for k in r["indices"]]==r["operand_labels"] and r["unit"]==src.unit
              and r["color"] in palette,"renderer mismatch")
        step = r["tick_step"]
        layout = Layout(r["template_family"],size,plot,step,8*step,r["value_labels"],step==20,bg)
        render(folder/r["image_path"],r["chart_type"],src,layout,r["values"],r["color"],font)
    for r in visual:
        r["image_sha256"] = sha(folder/r["image_path"])
    (folder/MANIFEST).write_bytes(lines(visual))
    (folder/"audit.json").write_bytes(encode(dict(**metadata(folder),pillow=PIL.__version__,font=sha(font))))
    return verify(folder)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--font",type=Path)
    args = parser.parse_args()
    if args.font:
        check(not args.root.exists(),"use an empty output path")
        check(generate(args.root/"data",args.font)==generate(args.root/"rebuild",args.font),"render drift")
    print(verify(args.root/"data")["manifest"])
