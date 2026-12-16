"""Factorial changes of one operand and one distractor with all ordered target positions."""
import argparse
from collections import Counter
from itertools import permutations, product
from pathlib import Path
import random
from shutil import copyfile

from build_offset import encode
from build_short_contrast import check, sha, read, lines, V3
from build_balanced_v4 import isolation
from score_response_v4 import DAY
from score_response_v4 import load, FRESH

PREV = DAY/"response-v4"
SEED = 121676
TEXT = ("观察这张图，{}比{}多多少{}？", "在图上，{}和{}的数量相差多少{}？")


def design(sources, palette):
    for ci, chart in enumerate(("bar", "line")):
        positions = list(permutations(range(5), 2))
        random.Random(SEED+ci).shuffle(positions)
        for i, (hi, lo) in enumerate(positions):
            rng = random.Random(SEED+100*ci+i+2)
            src = sources[chart][i % 3]
            step = (10, 20)[i % 2]
            other = rng.choice([j for j in range(5) if j not in (hi,lo)])
            low = rng.randrange(step, step*3)
            gap = [step, step//2, step//2-1, step-1, step+3][i//4]
            move = "high" if (i//2+ci)%2 == 0 else "low"
            high = low+gap+(step if move=="low" else 0)
            # A bigger gap always means either a rising upper point or a falling lower one.
            h0, l0 = high, high-gap
            h1, l1 = h0+(step if move=="high" else 0), l0-(step if move=="low" else 0)
            used = {h0,l0,h1,l1}
            extra = rng.choice([j for j in range(step,6*step) if j not in used and j+step not in used])
            used.update((extra,extra+step))
            fixed = iter(rng.sample([j for j in range(step,7*step) if j not in used],2))
            rest = [0 if j in (hi,lo,other) else next(fixed) for j in range(5)]
            scene = f"motion-{chart}-{i:02d}"
            labels = [src.labels[hi],src.labels[lo]]
            for state, distract in product(range(2), repeat=2):
                key = f"{scene}-{state}{distract}"
                values = rest.copy()
                values[hi], values[lo], values[other] = (h0,h1)[state], (l0,l1)[state], extra+step*distract
                yield dict(case_id=key, split="train", chart_type=chart, source_group=src.group,
                           template_family=f"v3-train-{step}-annotated", tick_step=step, value_labels=True,
                           block=scene, endpoint=move, target=state, distractor=distract, indices=[hi,lo,other],
                           task="difference", values=values, expected=gap+step*state, unit=src.unit,
                           operand_labels=labels, operands=[values[hi],values[lo]], answer_type="integer",
                           color=palette[(i//2+i//4)%2], question=TEXT[(i+ci+i//4)%2].format(*labels,src.unit),
                           image_path=f"images/{key}.png")


def anchors():
    original = read(V3/"data/train/manifest.jsonl")
    close = [x for x in read(PREV/"data/manifest.jsonl")[96:] if x["expected"] == x["tick_step"]//2-1]
    return [r for r in original if r["task"] in ("highest","read")] + close


def verify(rows):
    check(len(rows)==240 and rows[160:]==anchors() and len({r["case_id"] for r in rows})==240, "anchors")
    check(len({r["image_sha256"] for r in rows}) == 240, "duplicate image")
    moving = rows[:160]
    check(len({tuple(r["values"]) for r in moving}) == 160, "repeated series")
    for chart in ("line","bar"):
        counts = Counter(tuple(r["indices"][:2]) for r in moving if r["chart_type"]==chart)
        check(counts == {pair:4 for pair in permutations(range(5),2)}, "coverage")
    for i in range(0,160,4):
        block = moving[i:i+4]
        ref = block[0]
        hi,lo,off = ref["indices"]
        check(len({hi,lo,off}) == 3, "distinct indices")
        tick = ref["tick_step"]
        for r,(s,d) in zip(block,product(range(2),repeat=2),strict=True):
            check((r["target"],r["distractor"])==(s,d), "states")
            check(all(r[k]==ref[k] for k in ("block","question","unit","indices","color","tick_step",
                                               "chart_type","endpoint","source_group")), "uncontrolled condition")
            vs = ref["values"].copy()
            vs[off] += tick*d
            if ref["endpoint"]=="high":
                vs[hi] += tick*s
            else:
                vs[lo] -= tick*s
            check(vs==r["values"] and len(set(vs))==5 and 0<min(vs)<=max(vs)<tick*8, "chart drift")
            check(vs[hi]-vs[lo]==r["expected"]==ref["expected"]+tick*s and r["operands"]==[vs[hi],vs[lo]],
                  "wrong label")
    for directory in (V3/"data/dev",V3/"data/holdout",FRESH/"data/holdout"):
        isolation(rows, read(directory/"manifest.jsonl")+read(directory/"probes.jsonl"))
    diag = read(PREV/"neighbour/manifest.jsonl")
    for key in ("question","image_sha256","values"):
        check(not {str(r[key]) for r in moving} & {str(r[key]) for r in diag}, "neighbour leak")
    return dict(blocks=40, new_images=160, label_orders=len({tuple(sorted(range(5),key=r["values"].__getitem__))
                                                           for r in moving}),
                endpoints=Counter(r["endpoint"] for r in moving[::4]), controls=len(rows[160:]))


def generate(dest, data, font):
    import PIL
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render
    check(sha(font)==load(FRESH/"input-freeze.json")["font_sha256"], "font")
    size, plot, bg, colors = GEOMETRY["train"]
    lookup = {src.group:src for group in SOURCES["train"].values() for src in group}
    rows = list(design(SOURCES["train"], colors))
    (dest/"images").mkdir(parents=True, exist_ok=False)
    for r in rows:
        step = r["tick_step"]
        layout = Layout(r["template_family"],size,plot,step,step*8,True,step==20,bg)
        path = dest/r["image_path"]
        render(path,r["chart_type"],lookup[r["source_group"]],layout,r["values"],r["color"],font)
        r["image_sha256"] = sha(path)
    for r in anchors():
        path = dest/r["image_path"]
        copyfile(data/r["image_path"],path)
        check(sha(path)==r["image_sha256"], "anchor image")
        rows.append(r)
    audit = verify(rows)
    (dest/"manifest.jsonl").write_bytes(lines(rows))
    audit.update(pillow=PIL.__version__, font=sha(font), script=sha(Path(__file__)), manifest=sha(dest/"manifest.jsonl"))
    (dest/"audit.json").write_bytes(encode(audit))
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root","data","font"):
        parser.add_argument("--"+flag, type=Path, required=True)
    args = parser.parse_args()
    audits = [generate(args.root/n, args.data, args.font) for n in ("data","rebuild")]
    check(audits[0] == audits[1], "different renders")
    print(audits[0])
