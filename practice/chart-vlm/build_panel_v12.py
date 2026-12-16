"""New numeric series on the v11 transfer templates. No predictions enter the design."""
import argparse
from itertools import combinations
from pathlib import Path

from build_offset import encode
from build_transfer_v6 import rank_order
from build_triangle_v11 import (DAY, MANIFEST, P, SCENES, check, design as previous,
                                history as earlier, lines, load, read, sha)

# Shift all three targets together and set both distractors, left to right.
# Keep the ordering and each gap from v11, including the three differences per view.
SHIFTS = (
    (-10, (24, 68)), (-5, (49, 12)), (15, (29, 72)), (2, (62, 28)),
    (4, (23, 44)), (31, (76, 71)), (-10, (68, 22)), (-20, (11, 46)),
    (-10, (103, 31)), (10, (91, 149)), (6, (81, 48)), (8, (127, 42)),
    (-10, (58, 139)), (9, (64, 144)), (-8, (31, 77)), (7, (127, 33)),
)


def history():
    dec = P / "results"
    paths = earlier() + [DAY/"panel-v11/data/combined.jsonl", DAY/"mixed-v11/data/manifest.jsonl",
                         DAY/"response-v4/data/half.jsonl"]
    paths += [dec/"2026-12-08/release"/(split+"-manifest.jsonl")
              for split in ("train", "holdout", "confirmation")]
    paths += [dec/"2026-12-14/v3-point-train/data"/f"{kind}-{i:02d}.jsonl"
              for kind in ("distractor", "palette") for i in range(1, 5)]
    check(len(paths) == len(set(paths)) == 57, "history count")
    return paths


def design():
    result = []
    for old in previous():
        idx = old["scene"] - 1
        positions = SCENES[idx][1]
        delta, others = SHIFTS[idx]
        triple = [v + delta for v in old["triplet"]]
        rest = iter(others)
        values = [triple[positions.index(i)] if i in positions else next(rest) for i in range(5)]
        step = old["tick_step"]
        check(len(set(values)) == 5 and 0 < min(values) < max(values) < 8*step, "chart range")
        check(all(v % step for v in triple), "target at grid line")
        row = dict(old, values=values, triplet=triple)
        for field in ("case_id", "image_id", "pair_id", "image_path"):
            row[field] = old[field].replace("triangle-v11-", "triangle-v12-")
        check(rank_order(row) == rank_order(old), "rank changed")
        if row["task"] == "difference":
            hi, lo = row["operands"] = [values[k] for k in row["indices"]]
            check(hi - lo == row["expected"], "gap changed")
        else:
            row["expected"] += delta
        result.append(row)
    return result


def historical_pairs(prior):
    # Some early manifests store a high and a low probe on separate lines.
    # Check only fields available in the published input records.
    pairs = {tuple(sorted(r["operands"], reverse=True)) for r in prior
             if isinstance(r.get("operands"), list)}
    lows = {r["image_sha256"]: r["expected"] for r in prior if r.get("task") == "operand_low"}
    for r in prior:
        if r.get("task") == "operand_high":
            pairs.add((r["expected"], lows[r["image_sha256"]]))
        if "values" in r and "operands" not in r and r.get("task", "difference") == "difference":
            pairs.update((h, l) for h, l in combinations(sorted(r["values"], reverse=True), 2)
                         if h - l == r["expected"])
    return pairs


def exclude_seen(rows, prior):
    pairs = historical_pairs(prior)
    targets = {tuple(r["operands"]) for r in rows if r["task"] == "difference"}
    check(len(targets) == 48 and not targets.intersection(pairs), "repeated operand pair")
    series = {tuple(r["values"]) for r in rows}
    check(len(series) == 16 and not series.intersection(tuple(r["values"]) for r in prior if "values" in r),
          "repeated series")
    images = {r["image_sha256"] for r in rows}
    check(not images.intersection(r.get("image_sha256") for r in prior), "repeated image")
    return dict(historical_pairs=len(pairs), new_pairs=len(targets), new_series=len(series))


def metadata(folder):
    paths = history()
    overlap = exclude_seen(read(folder/MANIFEST), [r for f in paths for r in read(f)])
    return dict(scope="Seen question templates, new values. Transfer only. No independent release evidence.",
                design=sha(Path(__file__)), source=sha(P/"build_triangle_v11.py"),
                templates=sha(P/"build_transfer_v6.py"), control=sha(P/"build_prompt_v10.py"),
                renderer=sha(P/"build_release_data.py"), catalog=sha(P/"build_difference_v3.py"),
                history={f.relative_to(P).as_posix():sha(f) for f in paths},
                coverage=overlap, manifest=sha(folder/MANIFEST))


def verify(folder):
    rows = read(folder/MANIFEST)
    images = {r["image_path"]: r["image_sha256"] for r in rows}
    check(len(rows) == len({r["case_id"] for r in rows}) == 192, "request count")
    check(len(images) == len(set(images.values())) == 32, "image count")
    if (folder/"images").exists():
        for key, digest in images.items():
            check(sha(folder/key) == digest, "image drift")
    expected = [dict(r, image_sha256=images[r["image_path"]]) for r in design()]
    check((folder/MANIFEST).read_bytes() == lines(expected), "panel drift")
    info = load(folder/"audit.json")
    check(all(info[k] == v for k, v in metadata(folder).items()), "panel audit drift")
    return info


def generate(folder, font):
    import PIL
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render
    size, plot, bg, palette = GEOMETRY["train"]
    sources = {s.group:s for pool in SOURCES["train"].values() for s in pool}
    (folder/"images").mkdir(parents=True, exist_ok=False)
    rows = design()
    digests = {}
    for r in rows[::6]:
        src = sources[r["source_group"]]
        check([src.labels[k] for k in r["indices"]] == r["operand_labels"] and
              r["unit"] == src.unit and r["color"] in palette, "renderer mismatch")
        step = r["tick_step"]
        layout = Layout(r["template_family"], size, plot, step, 8*step, r["value_labels"], step==20, bg)
        image = folder/r["image_path"]
        render(image, r["chart_type"], src, layout, r["values"], r["color"], font)
        digests[r["image_path"]] = sha(image)
    for r in rows:
        r["image_sha256"] = digests[r["image_path"]]
    (folder/MANIFEST).write_bytes(lines(rows))
    info = dict(**metadata(folder), pillow=PIL.__version__, font=sha(font))
    (folder/"audit.json").write_bytes(encode(info))
    return verify(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    if args.font:
        check(not args.root.exists(), "use an empty output path")
        check(generate(args.root/"data", args.font) == generate(args.root/"rebuild", args.font), "render drift")
    print(verify(args.root/"data")["manifest"])
