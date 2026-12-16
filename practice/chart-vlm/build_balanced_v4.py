"""Cross wording, colour and gap without changing the rest of each training chart."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random

from build_short_contrast import V3, check, lines, read, sha

SEED = 121653
ORIGINAL = V3 / "data/train/manifest.jsonl"
ORIGINAL_SHA = "b23d861046a7d85f641ee10c6b9b281ae272bcaf33cacf1fbafd1880cad4c815"
FRESH_SHA = "9c03eae5a8bcbbb957f92ba92c127058ec58d75e76dd6d9b24e398c7564c71ad"
FONT_SHA = "d79c55e68b1131eea0cc1c47be4f572d964f28c682e143db2ad09c1e4cb07a3f"
QUESTIONS = ("读图计算，{}比{}多多少{}？", "请问图上{}与{}相差多少{}？")
CHARTS = ("bar", "line")
STEPS = (10, 20)


def gaps(step):
    return (step // 2 - 1, step // 2, step - 1, step, 2 * step, 3 * step)


def additions(sources, colors):
    """One independently sampled scene per cell; a fixed low point and six possible high points."""
    for repeat, ci, si, color, wording in product(range(2), repeat=5):
        chart, step = CHARTS[ci], STEPS[si]
        index = 8 * repeat + 4 * si + 2 * color + wording
        source = sources[chart][index % 3]
        rng = random.Random(SEED + ci * 16 + index)
        high, low = rng.sample(range(5), 2)
        mid = (repeat + color + wording + si + ci) % 2 == 0
        offset = step // 2 if mid else rng.choice([i for i in range(1, step) if i != step // 2])
        lo = rng.randrange(1, 5) * step + offset
        forbidden = {lo, *(lo + gap for gap in gaps(step))}
        fixed = iter(rng.sample([v for v in range(step, 7 * step + 1) if v not in forbidden], 3))
        series = [lo if i in (high, low) else next(fixed) for i in range(5)]
        labels = [source.labels[high], source.labels[low]]
        family = f"balanced-{chart}-{index:02d}"
        for n, gap in enumerate(gaps(step)):
            key = f"{family}-{n}"
            values = series.copy()
            values[high] += gap
            yield dict(split="train", case_id=key, chart_type=chart, tick_step=step,
                       scene=family, repeat=repeat, wording=wording, value_labels=False,
                       source_group=source.group, template_family=f"v3-train-{step}-axis",
                       task="difference", values=values, color=colors[color],
                       operand_labels=labels, operands=[lo + gap, lo],
                       question=QUESTIONS[wording].format(*labels, source.unit),
                       unit=source.unit, expected=gap, answer_type="integer",
                       image_path=f"images/{key}.png")


def audit_scenes(rows, sources, colors):
    groups = defaultdict(list)
    counts = Counter()
    for r in rows:
        groups[r["scene"]].append(r)
        counts[(r["repeat"], r["chart_type"], r["tick_step"], r["color"], r["wording"], r["expected"])] += 1
    expected = {(rep, chart, step, color, q, gap) for rep, chart, step, color, q in
                product(range(2), CHARTS, STEPS, colors, range(2)) for gap in gaps(step)}
    check(len(groups) == 32 and len(expected) == 192 and counts == Counter(expected), "unbalanced design")
    usage, position = Counter(), Counter()
    for group in groups.values():
        first = group[0]
        step = first["tick_step"]
        source = sources[first["source_group"]]
        hi, lo = (source.labels.index(label) for label in first["operand_labels"])
        usage[source.group] += 1
        position["midpoint" if first["values"][lo] % step == step // 2 else "other"] += 1
        check(sorted(r["expected"] for r in group) == list(gaps(step)), "incomplete scene")
        for r in group:
            values = r["values"]
            check(len(set(values)) == len(values) == 5 and 0 < min(values) <= max(values) < 8 * step, "series")
            check(all(r[k] == first[k] for k in ("repeat", "source_group", "chart_type", "color", "wording",
                                                  "tick_step", "question", "operand_labels")), "scene drift")
            check(all(x == first["values"][i] for i, x in enumerate(values) if i != hi), "fixed point drift")
            check(r["question"] == QUESTIONS[r["wording"]].format(*r["operand_labels"], source.unit)
                  and r["unit"] == source.unit and r["operands"] == [values[hi], values[lo]]
                  and r["expected"] == values[hi] - values[lo], "wrong target")
    check(sorted(usage.values()) == [5, 5, 5, 5, 6, 6] and position == {"midpoint": 16, "other": 16}, "coverage")
    return dict(scenes=len(groups), cells=len(counts), source_scenes=dict(usage), low_position=dict(position))


def isolation(train, evaluation):
    fields = ("case_id", "source_group", "template_family", "question", "image_sha256")
    result = {k: len({r[k] for r in train} & {r[k] for r in evaluation}) for k in fields}
    series = lambda rs: {tuple(r["values"]) for r in rs if "values" in r}
    result["series"] = len(series(train) & series(evaluation))
    check(not any(result.values()), f"evaluation collision: {result}")
    return result


def verify_inputs(train, fresh):
    audits = {}
    for label, root in (("dev", V3 / "data/dev"), ("v3", V3 / "data/holdout"), ("v4", fresh)):
        main, probes = root / "manifest.jsonl", root / "probes.jsonl"
        digest = sha256(main.read_bytes() + probes.read_bytes()).hexdigest()
        if label == "v4":
            check(digest == FRESH_SHA, "fresh freeze mismatch")
        else:
            expected = json.loads((V3 / "data/data-receipt.json").read_bytes())
            check(digest == expected["splits"][root.name]["files_sha256"]["combined.jsonl"], "v3 input drift")
        test = read(main) + read(probes)
        audits[label] = dict(sha256=digest, rows=len(test), overlap=isolation(train, test))
    return audits


def build(dest, font, fresh):
    import PIL
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render

    check(sha(font) == FONT_SHA and sha(ORIGINAL) == ORIGINAL_SHA, "input drift")
    size, plot, bg, colors = GEOMETRY["train"]
    source = {s.group: s for pool in SOURCES["train"].values() for s in pool}
    original = read(ORIGINAL)
    extra = list(additions(SOURCES["train"], colors))
    full = original + extra
    half = original + [r for r in extra if r["repeat"] == 0]
    check(len(half) == 192 and len(full) == len({r["case_id"] for r in full}) == 288, "membership")
    check(len({tuple(r["values"]) for r in full}) == 72 + 192, "unexpected sequence reuse")
    check(Counter(r["task"] for r in original) == {"difference": 48, "read": 32, "highest": 16}, "replay")
    summary = audit_scenes(extra, source, colors)
    (dest / "images").mkdir(parents=True, exist_ok=False)
    for r in full:
        step = r["tick_step"]
        layout = Layout(r["template_family"], size, plot, step, 8 * step, r["value_labels"], step == 20, bg)
        path = dest / r["image_path"]
        check(not path.exists() and path == dest / "images" / (r["case_id"] + ".png"), "image path")
        render(path, r["chart_type"], source[r["source_group"]], layout, r["values"], r["color"], font)
        digest = sha(path)
        check(r.setdefault("image_sha256", digest) == digest, "replayed image differs")
    check(len({r["image_sha256"] for r in full}) == 288, "image reuse")
    summary.update(seed=SEED, pillow=PIL.__version__, font_sha256=FONT_SHA,
                   original_sha256=ORIGINAL_SHA, replay_images=len(original),
                   evaluation=verify_inputs(full, fresh), files={})
    for name, records in (("manifest.jsonl", full), ("half.jsonl", half)):
        path = dest / name
        path.write_bytes(ORIGINAL.read_bytes() + lines(records[len(original):]))
        check(read(path) == records, "manifest encoding")
        summary["files"][name] = dict(sha256=sha(path), rows=len(records), tasks=dict(Counter(r["task"] for r in records)))
    (dest / "audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8", newline="\n")


def freeze(output, font, fresh):
    output.mkdir(parents=True, exist_ok=False)
    trees = []
    for folder in ("data", "rebuild"):
        root = output / folder
        build(root, font, fresh)
        trees.append({q.relative_to(root): sha(q) for q in root.rglob("*") if q.is_file()})
    check(trees[0] == trees[1] and len(trees[0]) == 291, "non-reproducible build")
    print("Matched 291 files. audit.json", trees[0][Path("audit.json")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("output", "font", "fresh"):
        parser.add_argument("--" + flag, type=Path, required=True)
    opts = parser.parse_args()
    freeze(opts.output, opts.font, opts.fresh)
