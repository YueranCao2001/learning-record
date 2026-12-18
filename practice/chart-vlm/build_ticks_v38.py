"""v38 paired tick and interior read diagnostic. No model selection or release."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

from build_ruler_v35 import ORIGINAL, SOURCE
from range_ruler_v35 import (PLOT, SIZE, STEP, V34, XS, archive, check, cooccurrences, encode,
                             historical_pairs, history, lines, load, original, questions,
                             read, scan, sha, ticks, y_at)

TOP = 240
# Frozen before inference. Train group, tick index, inside index, all values.
# Each chart type has identical multisets of tick values and absolute gaps.
# Positive and negative signed gaps both sum to 171 within each type.
SPECS = (
    ("v3-journey", 0, 3, (80, 179, 212, 147, 226)),
    ("v3-journey", 3, 1, (217, 176, 163, 120, 102)),
    ("v3-shift", 2, 0, (195, 109, 160, 202, 209)),
    ("v3-journey", 2, 4, (131, 216, 180, 155, 193)),
    ("v3-tasting", 3, 2, (115, 206, 88, 160, 223)),
    ("v3-shift", 4, 1, (53, 151, 205, 129, 180)),
    ("v3-tasting", 1, 4, (193, 200, 36, 111, 166)),
    ("v3-tasting", 0, 3, (220, 96, 12, 184, 207)),
    ("v3-cloth", 2, 3, (219, 196, 80, 136, 88)),
    ("v3-prints", 0, 4, (120, 167, 209, 36, 187)),
    ("v3-prints", 1, 0, (173, 160, 84, 228, 125)),
    ("v3-bags", 2, 1, (54, 215, 180, 201, 157)),
    ("v3-cloth", 1, 4, (213, 160, 225, 176, 131)),
    ("v3-bags", 3, 0, (144, 81, 191, 180, 226)),
    ("v3-prints", 1, 3, (186, 200, 26, 128, 228)),
    ("v3-bags", 4, 2, (59, 206, 186, 147, 220)),
)
RECENT = {
    "ruler-v35/data/manifest.jsonl": "d2f29bff05251f639c46376b0b08086e2a0e08915f6d66f3ed077393a3a91f64",
    "ruler-v35/range/data/manifest.jsonl": "1bf6dd839e6375c13f7eec60f0ae31df0d2bdf4845e7308c288d5de419e4e5dd",
    "ruler-v35/transfer/data/combined.jsonl": "3e0570c488b48f8772e7a6c10fc14ee0aba7d56fc14f60ef2031a383ea7415c8",
    "balance-v36/transfer/data/combined.jsonl": "aaba23b895393d18efa4fa30533858aeea27fd4840cae8edbd1bd49ca15eed47",
    "splice-v37/transfer/data/combined.jsonl": "7d9ae0c0cf761569796047bd72f152a4050cfb0448093a140103718fe6531dce",
    "splice-v37/pixel-pair/data/combined.jsonl": "f671c3e5eca3720b0b91af6710728abe3264830412738a51afc23b651fb02dc5",
}
VISIBLE = "f43bab46f5c1dea698917944a33c6636d7fd547c2d8fab835bb1ec34da92d048"


def make_scene(n, group, tick, inside, values):
    check(len(set(values)) == len(values) == 5 and all(type(v) is int and 12 <= v <= 228 for v in values),
          "unsafe or duplicate chart value")
    check(values[tick] % STEP == 0 and values[inside] % STEP != 0, "wrong tick and inside assignment")
    key = f"ticks-v38-{n:02d}"
    chart = original.chart(key, group, list(values), STEP, original.COLORS[(n-1)%2], False, "diagnostic")
    chart.update(scene=n, top_tick=TOP, bins=TOP//STEP, image_id=key, pair_id=key, pair_kind="tick_inside")
    i, j = sorted((tick,inside), key=values.__getitem__, reverse=True)
    diff, high, low = questions(chart, i, j)
    for r,index in ((high,i),(low,j)):
        r.update(point=index, position="tick" if index==tick else "inside",
                 question=f"读图回答，{r['read_label']}有多少{r['unit']}？")
    a,b = diff["operand_labels"]
    diff.update(position="mixed", question=f"读图计算，{a}比{b}多多少{diff['unit']}？")
    return [high,low,diff]


def validate(rows, visible, points, reads, v5):
    check(len(rows) == len({q["case_id"] for q in rows}) == 48, "panel coverage")
    seen, slots = set(), set()
    for n,spec in enumerate(SPECS,1):
        group = spec[0]
        block = rows[3*n-3:3*n]
        check(block == make_scene(n,*spec), "scene, prompt or order drift")
        check(not any(q["question"] in v5 for q in block), "v5 prompt overlap")
        check(not any((q["read_label"],q["expected"]) in reads for q in block[:2]), "past read")
        values = block[0]["values"]
        current = {(group,k,v) for k,v in enumerate(values)}
        pairs = original.all_pairs(values)
        check(not (pairs & visible or pairs & seen), "exposed numeric pair")
        check(not (current & points or current & slots), "exposed labelled point")
        seen.update(pairs)
        slots.update(current)
    check(len(seen)==160 and len(slots)==80, "pair or point reuse")
    for kind in ("bar","line"):
        part = [q for q in rows if q["chart_type"]==kind]
        tick = [q for q in part if q["position"]=="tick"]
        inside = [q for q in part if q["position"]=="inside"]
        check(Counter(q["role"] for q in tick) == {"high":4,"low":4}
              and sorted(q["expected"] for q in tick) == [80,120,160,160,180,180,200,220]
              and sum(q["expected"] for q in inside) == sum(q["expected"] for q in tick)
              and sorted(q["expected"] for q in part if q["role"]=="diff") == [13,29,34,35,36,56,67,72],
              "imbalanced diagnostic")


def design():
    visible,old,points,reads,_,base = history()
    # The earlier helper combines motion-v5 training with fresh-v5 holdout.
    # Reuse the training wording deliberately, never the holdout wording.
    v5 = {q["question"] for f in original.history() if "fresh-v5" in f.parts for q in read(f)}
    check(v5, "missing historical holdout prompts")
    check(all(sha(V34.parent/f)==h for f,h in RECENT.items()) and sha(SOURCE)==ORIGINAL, "source drift")
    recent = [q for f in RECENT for q in read(V34.parent/f)]
    visible.update(cooccurrences(recent)|historical_pairs(recent))
    old.update(q["image_sha256"] for q in recent)
    points.update((q["source_group"],i,v) for q in recent for i,v in enumerate(q["values"]))
    reads.update((q["read_label"],q["expected"]) for q in recent if q["task"]=="read")
    train = [q for q in read(SOURCE) if not q["value_labels"]]
    labels = {(q["source_group"],i,v) for q in train for i,v in enumerate(q["values"])}
    check(len(train)==48 and labels <= points and cooccurrences(train) <= visible, "v3 coverage")
    check(sha256(encode(sorted(visible))).hexdigest()==VISIBLE, "pair history drift")
    rows = [q for n,spec in enumerate(SPECS,1) for q in make_scene(n,*spec)]
    check({q["source_group"] for q in rows}=={q["source_group"] for q in train}, "wrong source groups")
    validate(rows,visible,points,reads,v5)
    meta = dict(scope="Paired diagnostic on train sources only. No selection or release.",
                script=sha(Path(__file__)), source=ORIGINAL, recent=RECENT, history=sha256(encode(base)).hexdigest(),
                historical_pairs=len(visible), historical_sha256=VISIBLE, new_visible_pairs=160,
                training_labelled_positions=len(labels), new_positions=80, rows=len(rows), images=16,
                font=base["font"], pillow="13.0.0", canvas=SIZE, plot=PLOT, step=STEP, top_tick=TOP)
    return rows,meta,old


def inverse():
    mapping = {y_at(v,TOP):v for v in range(TOP+1)}
    check(len(mapping)==TOP+1 and mapping[PLOT[1]]==TOP and mapping[PLOT[3]]==0, "pixel collision")
    return mapping


def build(root, font=None):
    rows,meta,old = design()
    folder = root/"diagnostic/data"
    manifest = folder/"manifest.jsonl"
    if font:
        import PIL
        from PIL import Image, ImageColor
        from build_difference_v3 import GEOMETRY, SOURCES
        from build_release_data import Layout, get_font, render
        check(not folder.exists() and sha(font)==meta["font"] and PIL.__version__==meta["pillow"],
              "environment or destination")
        sources = {s.group:s for group in SOURCES["train"].values() for s in group}
        size,plot,bg,palette = GEOMETRY["train"]
        check((size,plot,tuple(palette))==(SIZE,PLOT,original.COLORS), "render drift")
        face = get_font(font,17)
        boxes = []
        for value in range(0,TOP+1,STEP):
            a,b,c,d = face.getbbox(str(value),anchor="rm")
            x,y = PLOT[0]-12,y_at(value,TOP)
            boxes.append([x+a,y+b,x+c,y+d])
        (folder/"images").mkdir(parents=True)
    else:
        saved = load(folder/"audit.json")
        prior = read(manifest)
        boxes = saved["ticks"]["boxes"]
    mapping = inverse()
    centers,hashes = {},set()
    meta["ticks"] = ticks(STEP,TOP,boxes)
    check(meta["ticks"]["clearance"]>0, "tick label overlap")
    for n in range(0,len(rows),3):
        q = rows[n]
        key,path = q["image_id"],folder/q["image_path"]
        if font:
            src = sources[q["source_group"]]
            check([src.labels[i] for i in rows[n+2]["indices"]]==rows[n+2]["operand_labels"]
                  and src.unit==q["unit"], "source labels")
            layout = Layout(q["template_family"],size,plot,STEP,TOP,False,False,bg)
            render(path,q["chart_type"],src,layout,q["values"],q["color"],font)
            with Image.open(path) as img:
                check(img.size==SIZE and img.mode=="RGB" and img.format=="PNG", "image format")
                centers[key] = [scan([img.getpixel((x,y)) for y in range(SIZE[1])],q["chart_type"],
                                     ImageColor.getrgb(q["color"]),ImageColor.getrgb(bg)) for x in XS]
        else:
            centers[key] = saved["centers"][key]
        check([mapping.get(y) for y in centers[key]]==q["values"] and
              all(PLOT[1]+7 < y < PLOT[3]-7 for y in centers[key]), "ambiguous or clipped points")
        digest = sha(path) if font or path.exists() else prior[n]["image_sha256"]
        check(re.fullmatch("[0-9a-f]{64}",digest), "invalid hash")
        hashes.add(digest)
        for r in rows[n:n+3]:
            r["image_sha256"] = digest
    check(len(hashes)==16 and not hashes & old, "reused image")
    content = lines(rows)
    meta.update(centers=centers, manifest=sha256(content).hexdigest(), distinct_heights=len(mapping))
    archive(folder,{"manifest.jsonl":content,"audit.json":encode(meta)},not font)
    return rows


if __name__=="__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--font",type=Path)
    action.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    print(len(build(args.root,args.font)), "diagnostic rows")
