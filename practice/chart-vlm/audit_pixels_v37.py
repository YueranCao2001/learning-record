"""Post-hoc audit of v37 raster coordinates. Never used for selection or scoring."""
import argparse
from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import transfer_splice_v37 as v


def inverse(value, top):
    y = v.y_at(value, top)
    return [a for a in range(1, top) if v.y_at(a, top) == y]


def inspect_case(q, chart):
    values, top = q["values"], q["top_tick"]
    points = chart["points"]
    v.check([p[1] for p in points] == [v.y_at(a, top) for a in values], "wrong geometry")
    i, j = q["indices"]
    v.check(not q["value_labels"] and q["task"] == "difference" and
            [values[i], values[j]] == q["operands"] and
            values[i] - values[j] == q["expected"], "wrong inputs")
    choices = [inverse(values[k], top) for k in (i, j)]
    differences = sorted({a-b for a,b in product(*choices) if a > b})
    return dict(case_id=q["case_id"], scene=q["scene"], operands=q["operands"],
                vertical_px=points[j][1] - points[i][1], alternatives=choices,
                differences=differences, ambiguous_ends=sum(len(a)>1 for a in choices),
                correct={m:out["formatted"]["status"] == "correct" for m,out in q["outputs"].items()})


def witness(q, audit, font):
    """Regenerate geometry from the changed numbers and compare using the pinned renderer."""
    import PIL
    v.check({"pillow": PIL.__version__, "font": v.sha(font)} == audit["environment"], "render drift")
    i, j = q["indices"]
    v.check(q["scene"] == 9 and [i,j] == [4,0] and q["operands"] == [295,279]
            and not q["value_labels"], "witness drift")
    with TemporaryDirectory() as tmp:
        hashes = []
        for high in (295, 294):
            r = deepcopy(q)
            r["values"][i] = high
            r["triplet"][0] = r["operands"][0] = high
            r["expected"] = high - r["values"][j]
            geo = deepcopy(audit["geometry"])
            geo["charts"]["9"]["points"] = [[x, v.y_at(a,r["top_tick"])]
                                             for x,a in zip(v.XS,r["values"],strict=True)]
            folder = Path(tmp)/str(high)
            v.render_panel(folder, [r], font, geo)
            hashes.append(v.sha(folder/r["image_path"]))
        v.check(hashes == [q["image_sha256"]]*2, "PNGs differ")
        print("Re-rendered 295 and 294, identical PNG", hashes[0])


def audit_pixels(root, replay, font=None):
    data, scores = root/"transfer/data", root/"scores"
    audit = v.load(data/"audit.json")
    manifest = v.read(data/v.MANIFEST)
    rows = v.read(scores/"transfer.jsonl")
    v.check(len(rows) == len(manifest) == 192 and
            audit["manifest"] == v.sha(data/v.MANIFEST) and
            all(dict(q,outputs=r["outputs"]) == r for q,r in zip(manifest,rows)),
            "unaligned predictions")
    subset = [r for r in rows if r["task"]=="difference" and not r["value_labels"]]
    v.check(len({r["case_id"] for r in subset}) == len(subset) == 48, "incomplete axis group")
    cases = [inspect_case(r, audit["geometry"]["charts"][str(r["scene"])]) for r in subset]
    if font:
        witness(next(r for r in subset if r["case_id"]=="triangle-v37-09-a-hl"),audit,font)
    counts = {}
    for n in range(3):
        group = [r for r in cases if r["ambiguous_ends"] == n]
        counts[str(n)] = dict(n=len(group), **{m:sum(r["correct"][m] for r in group)
                                               for m in ("base", v.ARM)})
    for m in ("base", v.ARM):
        actual = v.load(scores/"transfer.json")["metrics"]["axis"]["formatted"]["correct"][m]
        v.check(sum(c[m] for c in counts.values()) == actual, "score mismatch")
    report = dict(scope="Post-hoc only. Integer pixel inverse on 1..top-1, descending pairs. "
                        "Does not impose generator priors, model preprocessing or change any gate.",
                  audit=v.sha(data/"audit.json"), scores=v.sha(scores/"transfer.jsonl"),
                  by_ambiguous_ends=counts, nonunique_differences=sum(len(r["differences"])>1 for r in cases),
                  at_most_two_px=sum(r["vertical_px"]<=2 for r in cases), cases=cases)
    v.archive(scores, {"pixels.json":v.encode(report)}, replay)
    print(counts, report["nonunique_differences"], report["at_most_two_px"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--font", type=Path, help="Also render both values and check original PNG hash.")
    parser.add_argument("--replay", action="store_true")
    args=parser.parse_args()
    audit_pixels(args.root, args.replay, args.font)
