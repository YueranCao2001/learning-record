"""v20. Across two passes preserve the question and chart, vary only number labels."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random

from build_point_v18 import COLORS, PANEL, all_pairs, ask, catalog, chart, check, encode, lines, load, panel, read, sha
from probe_layout_v19 import prior_files, verify as verify_probe

ARMS = ("repeat", "pair")
SEED = 608
DESIGN_SEED = 201217
CELLS = tuple(product(("bar", "line"), (10, 20)))


def schedule():
    order = list(range(64))
    Random(SEED).shuffle(order)
    return order


def history(v19):
    probes, meta = verify_probe(v19)
    paths = [v19/"data"/(k+".jsonl") for k in ("repeat", "shift")]
    audit = load(v19/"data/audit.json")
    check(all(sha(f) == audit["manifests"][f.stem] for f in paths), "v19 input drift")
    prior = [r for f in prior_files()+paths for r in read(f)] + probes
    pairs = panel.historical_pairs(prior)
    seen = {tuple(q["values"]) for q in prior if "values" in q}
    visible = pairs.union(*(all_pairs(v) for v in seen))
    hashes = {q.get("image_sha256") for q in prior}
    prompts = {q["question"] for q in probes}
    counts = dict(histories=meta["histories"], v19_train=audit["manifests"], v19_probe=meta["manifest"],
                  prior_targets=len(pairs), prior_cooccurrences=len(visible), prior_series=len(seen))
    return pairs, seen, visible, hashes, prompts, counts


def plan(rng, visible):
    """One gap per integer. All four chart/scale cells occur once per four consecutive gaps."""
    result = []
    for start in range(1, 33, 4):
        cells = list(CELLS)
        rng.shuffle(cells)
        if start == 9:
            # No fresh gap-9 comparison within [5,160]. Keep 13 vs 4 clearly above a bar baseline.
            cells = [("bar", 10), ("line", 20)] + [c for c in cells if c not in (("bar", 10), ("line", 20))]
        for gap, (kind, step) in enumerate(cells, start):
            candidates = [(x+gap, x) for x in range(5, 8*step-5-gap) if (x+gap, x) not in visible]
            if gap == 9:
                candidates = [(13, 4)]
            check(candidates, "no fresh target for gap "+str(gap))
            h, l = rng.choice(candidates)
            check((h, l) not in visible, "historical comparison")
            result.append((kind, step, h, l))
    rng.shuffle(result)
    return result


def series(rng, plan, old, seen):
    targets = {(h, l) for _, _, h, l in plan}
    used = set(seen)
    ranks = Counter()
    # Small gaps have few possible rank combinations. Prefer less represented feasible ones.
    selected = {}
    for kind, step, h, l in sorted(plan, key=lambda t: t[2]-t[3]):
        options = {}
        for _ in range(2000):
            values = [h, l] + rng.sample(range(5, 8*step-5), 3)
            if len(set(values)) != 5:
                continue
            visible = all_pairs(values)
            if visible & old or visible & targets != {(h, l)}:
                continue
            if any(a-b < 3 for a, b in visible-{(h, l)}):
                continue
            rng.shuffle(values)
            if tuple(values) in used:
                continue
            order = sorted(values, reverse=True)
            positions = order.index(h)+1, order.index(l)+1
            options[positions] = values
        check(options, "no context for "+str((h, l)))
        rank = min(options, key=lambda k: (ranks[k], rng.random()))
        ranks[rank] += 1
        selected[h, l] = options[rank], rank
        used.add(tuple(options[rank]))
    return selected, ranks


def design(v19):
    old, seen, visible, hashes, prompts, counts = history(v19)
    rng = Random(DESIGN_SEED)
    specs = plan(rng, visible)
    charts, ranks = series(rng, specs, old, seen)
    names = catalog()
    arms = {arm: [None]*64 for arm in ARMS}
    order = schedule()
    groups, colours = Counter(), Counter()
    for i, (kind, step, h, l) in enumerate(specs):
        values, rank = charts[h, l]
        hi, lo = values.index(h), values.index(l)
        available = []
        for group, (typ, unit, labels) in names.items():
            if typ == kind and f"读图计算，{labels[hi]}比{labels[lo]}多多少{unit}？" not in prompts:
                available.append(group)
        check(available, "all prompts overlap v19 probe")
        group = min(available, key=lambda g: (groups[g], rng.random()))
        groups[group] += 1
        colour = COLORS[colours[kind, step] % 2]
        colours[kind, step] += 1
        for arm, second in product(ARMS, (False, True)):
            labelled = arm == "pair" and second
            key = f"pair-v20-{i+1:02d}"
            common = chart(key+("-labels" if labelled else "-axis"), group, values, step, colour, labelled)
            common.update(scene=i+1, second=second, gap=h-l, high_rank=rank[0], low_rank=rank[1],
                          top_tick=8*step)
            q = ask(common, key+"-"+str(int(second)), hi, lo)
            check(q["question"] not in prompts, "v19 question reuse")
            arms[arm][order[i+32*second]] = q
    validate(arms)
    counts.update(seed=SEED, design_seed=DESIGN_SEED, sources=dict(groups),
                  ranks={f"{x}-{y}": ranks[x, y] for x, y in sorted(ranks)},
                  non_adjacent=sum(n for (x, y), n in ranks.items() if y-x > 1))
    return arms, counts, hashes


def validate(arms):
    check(set(arms) == set(ARMS), "missing arm")
    order = schedule()
    for rows in arms.values():
        check(len(rows) == len({q["case_id"] for q in rows}) == 64, "row count")
    repeat, pair = ([arms[k][i] for i in order] for k in ARMS)
    check(repeat[:32] == pair[:32], "first presentation changed")
    check(len({tuple(r["values"]) for r in repeat}) == 32, "duplicate series")
    check(sorted(q["expected"] for q in repeat[:32]) == list(range(1, 33)), "gap coverage")
    check({q["source_group"] for q in repeat} == set(catalog()), "source coverage")
    check({((q["expected"]-1)//4, q["chart_type"], q["tick_step"]) for q in repeat} ==
          {(n, k, t) for n in range(8) for k, t in CELLS}, "scale or chart imbalance")
    for j, (q, a, b) in enumerate(zip(repeat[:32], repeat[32:], pair[32:], strict=True), 1):
        check(q["scene"] == j and not q["second"] and not q["value_labels"]
              and a["second"] and not a["value_labels"] and b["value_labels"], "exposure sequence")
        check(q.keys() == a.keys() == b.keys() and
              {k for k in q if q[k] != a[k]} == {"second", "case_id"}, "changed repeat")
        allowed = {"template_family", "image_path", "value_labels"}
        if "image_sha256" in a:
            allowed.add("image_sha256")
        check({k for k in a if a[k] != b[k]} == allowed, "changed pair")
        hi, lo = q["indices"]
        h, l = q["values"][hi], q["values"][lo]
        labels = catalog()[q["source_group"]][2]
        ranked = sorted(q["values"], reverse=True)
        check(q["split"] == "train" and q["task"] == "difference" and q["operands"] == [h, l]
              and q["expected"] == q["gap"] == h-l and q["operand_labels"] == [labels[hi], labels[lo]]
              and q["high_rank"] == ranked.index(h)+1 and q["low_rank"] == ranked.index(l)+1,
              "wrong target")
    check(any(q["low_rank"]-q["high_rank"] > 1 for q in repeat), "only adjacent ranks")


def audit(folder, counts):
    return dict(**counts, design=sha(Path(__file__)), font=load(PANEL/"audit.json")["font"],
                manifests={a: sha(folder/(a+".jsonl")) for a in ARMS})


def verify(root, v19, images=False):
    folder = root/"data"
    arms, counts, old_hashes = design(v19)
    by_path = {}
    for arm, rows in arms.items():
        file = folder/(arm+".jsonl")
        for q, saved in zip(rows, read(file), strict=True):
            key = q["image_path"]
            digest = q["image_sha256"] = saved["image_sha256"]
            check(by_path.setdefault(key, digest) == digest, "image mismatch")
        check(file.read_bytes() == lines(rows), "manifest drift")
    validate(arms)
    digests = set(by_path.values())
    check(len(by_path) == len(digests) == 64 and not old_hashes & digests, "image reuse")
    if images:
        for key, digest in by_path.items():
            check(sha(folder/key) == digest, "image drift")
    meta = audit(folder, counts)
    check((folder/"audit.json").read_bytes() == encode(meta), "audit drift")
    return arms, meta


def build(root, v19, font):
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render

    folder = root/"data"
    check(sha(font) == load(PANEL/"audit.json")["font"] and not folder.exists(), "wrong font or reused path")
    arms, counts, _ = design(v19)
    size, plot, bg, palette = GEOMETRY["train"]
    sources = {s.group: s for pool in SOURCES["train"].values() for s in pool}
    (folder/"images").mkdir(parents=True, exist_ok=False)
    for q in arms["pair"]:
        src = sources[q["source_group"]]
        check(q["color"] in palette and q["unit"] == src.unit, "chart style")
        step = q["tick_step"]
        layout = Layout(q["template_family"], size, plot, step, 8*step, q["value_labels"], step == 20, bg)
        render(folder/q["image_path"], q["chart_type"], src, layout, q["values"], q["color"], font)
    for arm, rows in arms.items():
        for q in rows:
            q["image_sha256"] = sha(folder/q["image_path"])
        (folder/(arm+".jsonl")).write_bytes(lines(rows))
    (folder/"audit.json").write_bytes(encode(audit(folder, counts)))
    return verify(root, v19, images=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--v19", required=True, type=Path)
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    _, meta = (build(args.root, args.v19, args.font) if args.font else verify(args.root, args.v19))
    print("v20", meta["manifests"], "nonadjacent", meta["non_adjacent"])
