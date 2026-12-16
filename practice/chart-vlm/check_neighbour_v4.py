"""A training-source diagnostic after the v4 decision. Only vary the target and its neighbour."""
import argparse
from pathlib import Path
from itertools import product
from collections import Counter
from build_short_contrast import read, lines, sha, check, P, V3
from build_offset import encode
from score_response_v4 import DAY, FRESH, load, archive
from review_chart_gaps import parse

SOURCE = DAY/"response-v4"


def series(step, index, target, neighbour):
    # A full factorial: one tick vs two ticks. The extra point is never an operand.
    low = step + 1 + index
    return [low, 4*step+2, 7*step-1, low+step*(1+target), 5*step+1+neighbour*step]


def render_folder(root, font):
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render
    check(sha(font) == load(FRESH/"input-freeze.json")["font_sha256"], "font")
    (root/"images").mkdir(parents=True, exist_ok=False)
    size, plot, bg, colors = GEOMETRY["train"]
    examples = []
    for ci, chart in enumerate(("bar", "line")):
        for idx, src in enumerate(SOURCES["train"][chart]):
            for step, target, near in product((10, 20), range(2), range(2)):
                name = f"{chart}-{idx}-{step}"
                key = f"{name}-{target}{near}"
                image = f"images/{key}.png"
                values = series(step, 3*ci+idx, target, near)
                layout = Layout("train-neighbour", size, plot, step, step*8, True, step == 20, bg)
                render(root/image, chart, src, layout, values, colors[idx % 2], font)
                examples.append(dict(case_id=key, split="diagnostic", source_group=src.group,
                    chart_type=chart, block=name, tick=step, target=target, near=near, values=values,
                    image_path=image, image_sha256=sha(root/image),
                    question=f"读图计算，{src.labels[3]}比{src.labels[0]}多多少{src.unit}？",
                    unit=src.unit, expected=values[3]-values[0]))
    (root/"manifest.jsonl").write_bytes(lines(examples))


def verify(rows):
    check(len(rows) == 48 == len({r["image_sha256"] for r in rows}) == len({r["case_id"] for r in rows}), "size")
    history = []
    for path in (SOURCE/"data", V3/"data/dev", V3/"data/holdout", FRESH/"data/holdout"):
        history += read(path/"manifest.jsonl")
    check(not {tuple(r["values"]) for r in rows} & {tuple(r["values"]) for r in history}, "seen values")
    check(not {r["image_sha256"] for r in rows} & {r["image_sha256"] for r in history}, "seen image")
    blocks = {}
    for r in rows:
        chart, idx, step = r["block"].split("-")
        t, n = r["target"], r["near"]
        check(r["values"] == series(int(step), 3*int(chart=="line")+int(idx), t, n) and
              r["expected"] == (1+t)*r["tick"] and r["tick"] == int(step), "target")
        blocks.setdefault(r["block"], {})[t, n] = r
    check(len(blocks) == 12 and all(len(group)==4 and len({x["question"] for x in group.values()})==1
                                  for group in blocks.values()), "blocks")
    return blocks


def evaluate(root, replay):
    cases = read(root/"manifest.jsonl")
    blocks = verify(cases)
    receipt = load(root/"model/run-receipt.json")
    reference = load(SOURCE/"independent/candidate/run-receipt.json")
    check(receipt["cases"] == 48 and receipt["manifest_sha256"] == sha(root/"manifest.jsonl"), "receipt")
    for field in ("model_id", "revision", "weight_sha256", "generation", "runner_sha256",
                  "model_config", "adapter_sha256", "software"):
        check(receipt[field] == reference[field], "drift: "+field)
    outputs = read(root/"model/predictions.jsonl")
    check([r["case_id"] for r in outputs] == [r["case_id"] for r in cases], "coverage")
    answers = {}
    for c, r in zip(cases, outputs, strict=True):
        q = parse(r["output"])
        check(q["unit"] == c["unit"], "unexpected unit")
        answers[c["case_id"]] = q["answer"]
    details = {}
    totals = {}
    for name, group in blocks.items():
        values = {(t,n): answers[r["case_id"]] for (t,n),r in group.items()}
        by_target = [values[1,n]-values[0,n] for n in (0,1)]
        by_near = [values[t,1]-values[t,0] for t in (0,1)]
        counts = Counter(total=4, correct=sum(values[k]==r["expected"] for k,r in group.items()),
                         target_trials=2, correct_change=by_target.count(group[0,0]["tick"]),
                         neighbour_trials=2, unexpected_changes=sum(i!=0 for i in by_near),
                         neighbour_exact_tick=by_near.count(group[0,0]["tick"]))
        for key in ("all", group[0,0]["chart_type"]):
            totals.setdefault(key, Counter()).update(counts)
        details[name] = dict(target_deltas=by_target, neighbour_deltas=by_near,
                             answers={r["case_id"]:values[k] for k,r in group.items()})
    summary = dict(scope="Post-decision diagnostic, never applied to scoring or selection.",
                   totals=totals, details=details, script=sha(Path(__file__)),
                   predictions=sha(root/"model/predictions.jsonl"), receipt=sha(root/"model/run-receipt.json"))
    archive(root, {"audit.json": encode(summary)}, replay)
    print(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--font", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.font:
        render_folder(args.root, args.font)
        verify(read(args.root/"manifest.jsonl"))
    else:
        evaluate(args.root, args.replay)
