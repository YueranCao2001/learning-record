"""Disjoint v19 chart controls: change one value or translate all pixels down by eight."""
import argparse
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from random import Random
from statistics import mean

from build_layout_v18 import SHIFTS, translated
from build_point_v18 import (COLORS, DAY, P, PANEL, TOP, all_pairs, ask, catalog, chart, check,
                             encode, history, lines, load, operands, panel, read, residue_plan, sha)
from probe_ratio_v14 import REFERENCE, REF_SHA
from score_dual_v15 import changes
from score_prompt_v10 import read_run
from score_response_v4 import archive

ARMS = ("repeat", "shift")
TASKS = ("read", "difference")
VIEWS = ("original", "down")
SCENES = range(1, 17)
OFFSETS = (0, 1)
OLD = DAY / "point-v18"
SEED = 191217


def prior_files():
    return history() + [OLD / name for name in (
        "data/difference.jsonl", "data/point.jsonl", "data/mixed.jsonl", "data/readback.jsonl",
        "data/probe.jsonl", "layout/data/manifest.jsonl")]


def draw_values(rng, a, b, move, rank, used):
    """Keep even incidental pairs out of earlier charts and all other new scenes."""
    choices = [(h, l) for h in range(48+a, 149, 4) for l in range(28+b, h-7, 4)
               if h-l <= 42 and all(operands(h, l, move, d) not in used for d in OFFSETS)]
    rng.shuffle(choices)
    for h, l in choices:
        endpoints = {v for d in OFFSETS for v in operands(h, l, move, d)}
        pool = [k for k in range(8, 157) if (k < l or k > h) and
                all(abs(v-k) >= 4 and (max(v, k), min(v, k)) not in used for v in endpoints)]
        triples = [t for t in combinations(pool, 3) if sum(v > h for v in t) == rank-1
                   and t[1]-t[0] >= 4 and t[2]-t[1] >= 4 and not all_pairs(t) & used]
        if triples:
            others = list(rng.choice(triples))
            rng.shuffle(others)
            return h, l, others
    raise ValueError(f"no unseen values for rank {rank}, residues {a}/{b}, move {move}")


def design():
    files = prior_files()
    prior = [q for path in files for q in read(path)]
    targets = panel.historical_pairs(prior)
    old = targets.union(*(all_pairs(q["values"]) for q in prior if "values" in q))
    training = [q for k in ("difference", "point") for q in read(OLD/"data"/(k+".jsonl"))]
    prompts = {q["question"] for q in training}
    names = catalog()
    rng = Random(SEED)
    slots = {m: list(product(("bar", "line"), range(1, 5))) for m in ("high", "low")}
    for values in slots.values():
        rng.shuffle(values)
    cells = residue_plan(True)
    rng.shuffle(cells)
    rows, used = [], set(old)
    counts = Counter()
    for scene, (a, b, move) in enumerate(cells, 1):
        kind, rank = slots[move].pop()
        group = [g for g in names if names[g][0] == kind][counts[kind] % 3]
        colour = COLORS[counts[kind] % 2]
        counts[kind] += 1
        _, unit, labels = names[group]
        h, l, others = draw_values(rng, a, b, move, rank, used)
        questions = []
        for hi, lo in product(range(5), repeat=2):
            if hi == lo:
                continue
            label = labels[hi if move == "high" else lo]
            query = f"读图回答，{label}有多少{unit}？"
            diff = f"读图计算，{labels[hi]}比{labels[lo]}多多少{unit}？"
            if query not in prompts and diff not in prompts:
                questions.append((hi, lo, label, query))
        check(questions, "no disjoint prompt")
        hi, lo, label, query = rng.choice(questions)
        for d in OFFSETS:
            x, y = operands(h, l, move, d)
            values = others.copy()
            for i, value in sorted(((hi, x), (lo, y))):
                values.insert(i, value)
            used.update(all_pairs(values))
            for view in VIEWS:
                key = f"layout-v19-probe-{scene:02d}-{d}-{view}"
                item = chart(key, group, values, 20, colour, False, "probe")
                item.update(scene=scene, offset=d, moving=move, high_rank=rank, gap=x-y,
                            top_tick=TOP, layout=view)
                rows.append(dict(item, case_id=key+"-read", task="read", read_label=label,
                                 question=query, expected=x if move == "high" else y))
                rows.append(ask(item, key+"-diff", hi, lo))
    validate(rows)
    check(not prompts & {q["question"] for q in rows}, "v18 training prompt reused")
    check(len(used-old) == 16*14, "reused number pair")
    meta = dict(seed=SEED, prior_targets=len(targets), prior_cooccurrences=len(old),
                distinct_new_pairs=len(used-old), target_pairs=32,
                histories={f.relative_to(P).as_posix(): sha(f) for f in files})
    return rows, meta, {q.get("image_sha256") for q in prior}


def validate(rows):
    index = {(q["scene"], q["offset"], q["layout"], q["task"]): q for q in rows}
    check(len(rows) == len({q["case_id"] for q in rows}) == 128 and
          set(index) == set(product(SCENES, OFFSETS, VIEWS, TASKS)), "probe coverage")
    for d in OFFSETS:
        group = [index[i, d, "original", "difference"] for i in SCENES]
        check({(q["chart_type"], q["high_rank"], q["moving"]) for q in group} ==
              set(product(("bar", "line"), range(1, 5), ("high", "low"))), "strata")
        check(len({tuple(v % 4 for v in q["operands"]) for q in group}) == 16, "residues")
    for s, d, view in product(SCENES, OFFSETS, VIEWS):
        r, q = (index[s, d, view, task] for task in TASKS)
        origin = index[s, 0, "original", "difference"]
        hi, lo = origin["indices"]
        values = origin["values"].copy()
        i = int(origin["moving"] == "low")
        values[(hi, lo)[i]] += -d if i else d
        labels = catalog()[q["source_group"]][2]
        x, y = values[hi], values[lo]
        fields = ("moving", "high_rank", "color", "unit", "chart_type", "source_group")
        check(all(r[k] == q[k] == origin[k] for k in fields) and r["image_path"] == q["image_path"]
              and r["values"] == q["values"] == values and q["indices"] == [hi, lo]
              and q["operands"] == [x, y] and q["operand_labels"] == [labels[hi], labels[lo]]
              and q["expected"] == q["gap"] == r["gap"] == x-y == origin["gap"]+d
              and r["expected"] == q["operands"][i] and r["read_label"] == q["operand_labels"][i]
              and q["question"] == origin["question"]
              and r["question"] == index[s, 0, "original", "read"]["question"], "unpaired question")
        check([sorted(values, reverse=True).index(v)+1 for v in (x, y)] ==
              [q["high_rank"], q["high_rank"]+1], "wrong rank")
    return index


def draw(folder, font, rows):
    from PIL import Image
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render
    from pixel_point_v18 import check_pair

    size, plot, bg, palette = GEOMETRY["train"]
    sources = {s.group: s for pool in SOURCES["train"].values() for s in pool}
    (folder/"images").mkdir(parents=True, exist_ok=False)
    grid = validate(rows)
    pixels = []
    for s in SCENES:
        for d in OFFSETS:
            a, b = (grid[s, d, v, "difference"] for v in VIEWS)
            check(a["color"] in palette, "unexpected colour")
            layout = Layout(a["template_family"], size, plot, 20, TOP, False, True, bg)
            path = folder/a["image_path"]
            render(path, a["chart_type"], sources[a["source_group"]], layout, a["values"], a["color"], font)
            with Image.open(path) as image:
                moved = translated(image, "down", bg)
                moved.save(folder/b["image_path"], format="PNG")
                with Image.open(folder/b["image_path"]) as saved:
                    check(saved.size == size and saved.mode == "RGB" and
                          saved.tobytes() == moved.tobytes(), "saved layout drift")
        y0, y1 = check_pair(folder, grid[s, 0, "original", "difference"], grid[s, 1, "original", "difference"])
        pixels.append(dict(scene=s, before=y0, after=y1, dy=y1-y0))
    return pixels


def verify(root, images=False, font=None):
    folder = root/"probe/data"
    rows, meta, previous = design()
    meta.update(wrapper=sha(Path(__file__)), font=load(PANEL/"audit.json")["font"],
                down_px=8, verified_inverse_rgb=32)
    check(SHIFTS["down"] == (0, 8), "shift changed")
    manifest = folder/"manifest.jsonl"
    pixels = folder/"pixels.json"
    if font is not None:
        check(sha(font) == meta["font"] and not folder.exists(), "wrong font or existing probe")
        pixels.write_bytes(encode(draw(folder, font, rows)))
        for q in rows:
            q["image_sha256"] = sha(folder/q["image_path"])
        manifest.write_bytes(lines(rows))
    else:
        for q, saved in zip(rows, read(manifest), strict=True):
            q["image_sha256"] = saved["image_sha256"]
    by_path = {}
    for q in rows:
        digest = q["image_sha256"]
        check(by_path.setdefault(q["image_path"], digest) == digest, "different hashes for same image")
    hashes = set(by_path.values())
    check(len(by_path) == len(hashes) == 64 and not previous & hashes, "image reuse")
    if images or font is not None:
        for path, digest in by_path.items():
            check(sha(folder/path) == digest, "pixel drift")
    check(manifest.read_bytes() == lines(rows), "probe manifest drift")
    meta.update(manifest=sha(manifest), pixels=sha(pixels))
    archive(folder, {"audit.json": encode(meta)}, font is None)
    return rows, meta


def summarize(rows):
    grid = validate(rows)
    tables, flags = {}, {}
    for arm in ARMS:
        def raw(s, d, view, task):
            return grid[s, d, view, task]["outputs"][arm]["raw"]

        def number(s, d, view, task):
            ans = raw(s, d, view, task)
            return ans["observed"] if ans["unit_correct"] and type(ans["observed"]) is int else None

        def correct(s, d, view, task):
            ok = raw(s, d, view, task)["status"] == "correct"
            check(ok == (number(s, d, view, task) == grid[s, d, view, task]["expected"]),
                  "strict score mismatch")
            return ok

        def track(tag, mapping):
            flags[arm][tag] = mapping
            return dict(n=len(mapping), count=sum(mapping.values()), ids=[k for k, ok in mapping.items() if ok])

        tables[arm], flags[arm] = {}, {}
        for task in (*TASKS, "joint"):
            active = TASKS if task == "joint" else (task,)
            records = {}
            exact = {}
            table = tables[arm][task] = {}
            for v in VIEWS:
                records[v] = {f"{s:02d}-{d}": all(correct(s, d, v, k) for k in active)
                              for s, d in product(SCENES, OFFSETS)}
                exact[v] = {s: all(records[v][f"{s:02d}-{d}"] for d in OFFSETS) for s in SCENES}
                prefix = task+"_"+v+"_"
                data = table[v] = dict(level=track(prefix+"level", records[v]),
                                       pair=track(prefix+"pair", exact[v]))
                if task != "joint":
                    errors, delta, direction, invalid = [], {}, {}, []
                    for s in SCENES:
                        x, y = (number(s, d, v, task) for d in OFFSETS)
                        u, w = (grid[s, d, v, task]["expected"] for d in OFFSETS)
                        errors.extend(abs(a-b) for a, b in ((x, u), (y, w)) if a is not None)
                        if x is None or y is None:
                            invalid.append(s)
                            delta[s] = direction[s] = False
                        else:
                            delta[s] = y-x == w-u
                            direction[s] = (y-x)*(w-u) > 0
                    data.update(usable=len(errors), mae=mean(errors) if errors else None,
                                invalid_pairs=invalid, delta=track(prefix+"delta", delta),
                                direction=track(prefix+"direction", direction))
            table["layout_changes"] = changes(records["original"], records["down"])
            table["both_views"] = track(task+"_both_views", {
                key: all(records[v][key] for v in VIEWS) for key in records["original"]})
            table["both_pairs"] = track(task+"_both_pairs", {
                s: all(exact[v][s] for v in VIEWS) for s in SCENES})
            if task != "joint":
                buckets = {key: [] for key in ("same_correct", "same_wrong", "changed", "invalid")}
                for s, d in product(SCENES, OFFSETS):
                    key = f"{s:02d}-{d}"
                    a, b = (number(s, d, v, task) for v in VIEWS)
                    if a is None or b is None:
                        state = "invalid"
                    elif a != b:
                        state = "changed"
                    else:
                        state = "same_correct" if records["original"][key] else "same_wrong"
                    buckets[state].append(key)
                table["stability"] = buckets
    comparison = {k: changes(before, flags["shift"][k]) for k, before in flags["repeat"].items()}
    return tables, comparison


def score(root, replay):
    rows, meta = verify(root, images=not replay)
    cases = {q["case_id"]: q for q in rows}
    manifest = root/"probe/data/manifest.jsonl"
    dev = root/"scores/dev.json"
    adapters = load(dev)["adapters"]
    check(sha(REFERENCE) == REF_SHA, "reference drift")
    runs, sizes, scores = {}, {}, {}
    for arm in ARMS:
        check(adapters[arm], "missing adapter")
        scores[arm], sizes[arm], runs[arm] = read_run(root/"probe"/arm, cases, load(REFERENCE),
                                                      adapters[arm], manifest)
    check(sizes["repeat"] == sizes["shift"], "prompt lengths differ")
    for q in rows:
        q["outputs"] = {a: scores[a][q["case_id"]] for a in ARMS}
    tables, comparison = summarize(rows)
    report = dict(scope="Raw strict. Diagnostics only. No selection. Level IDs are scene-offset. "
                        "Pair IDs are scenes. Joint requires both read and direct difference. "
                        "Delta, direction and stability require integers and correct units.",
                  data=meta["manifest"], audit=sha(root/"probe/data/audit.json"),
                  dev=sha(dev), runs=runs, arms=tables, repeat_to_shift=comparison)
    archive(root/"scores", {"probe.json": encode(report), "probe.jsonl": lines(rows)}, replay)
    for arm, data in tables.items():
        for k, t in data.items():
            print(arm, k, "original/down", [t[v]["level"]["count"] for v in VIEWS],
                  "both views", t["both_views"]["count"], "both pairs", t["both_pairs"]["count"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--font", type=Path)
    mode.add_argument("--score", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.score or args.replay:
        score(args.root, args.replay)
    else:
        data, audit = verify(args.root, font=args.font)
        print("probe", len(data), audit["manifest"])
