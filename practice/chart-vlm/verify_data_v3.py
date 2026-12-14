"""Audit the two v3 builds and bind their inputs to the CPU template preflight."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

from PIL import Image, ImageColor

import build_annotation_audit as annotation
import build_confirmation_data as confirmation
import build_dev as original
import build_difference_v2 as v2
import build_offgrid_difference as offgrid
import build_release_data as release
from build_difference_v3 import GEOMETRY, PROMPTS, ROOT, SEEDS, SOURCES, digest
from score_dev import evaluate, read_cases
from score_difference_v2 import group_cases


FIELDS = ("image_sha256", "question", "source_group", "template_family")
TRAIN_TASKS = {"difference": 48, "read": 32, "highest": 16}
PINNED = ("release-protocol-v1.json", "difference-protocol-v2.json", "score_dev.py",
          "score_difference_v2.py", "score_offgrid_difference.py", "compare_release.py",
          "format_chart_output.py", "train_lora.py", "run_baseline.py")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def archived():
    roots = ("2026-12-08", "2026-12-09", "2026-12-10", "2026-12-14/diagnosis", "2026-12-14/v2")
    paths = sorted(p for root in roots for p in (ROOT / "results" / root).rglob("*.jsonl")
                   if p.name.endswith(("manifest.jsonl", "probes.jsonl")))
    rows = [r for path in paths for r in read_cases(path).values()]
    keys = {k: {r[k] for r in rows if k in r} for k in FIELDS}
    require(len(paths) == 12 and len(keys["image_sha256"]) == 414, "incomplete historical data")
    # Some early manifests omit source identifiers. Also inspect the actual chart text.
    pools = (annotation.SOURCES, offgrid.SOURCES, confirmation.SOURCES,
             *release.SOURCES.values(), *v2.SOURCES.values())
    sources = [*original.PAIRS, *(s for pool in pools for items in pool.values() for s in items)]
    keys["title"] = {s.title for s in sources}
    keys["label"] = {label for s in sources for label in s.labels}
    scripts = (original, annotation, offgrid, confirmation, release, v2)
    return keys, {
        "files_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
        "generators_sha256": {Path(m.__file__).name: digest(Path(m.__file__)) for m in scripts},
        "source_definitions": len(sources), "unique_labels": len(keys["label"]),
        "unique_images": len(keys["image_sha256"]), "rows": len(rows),
        "rows_missing_field": {k: sum(k not in r for r in rows) for k in FIELDS},
    }


def audit_chart(folder, row, source):
    key, split, step = row["case_id"], row["split"], row["tick_step"]
    values = row["values"]
    require(len(set(values)) == len(values) == 5 and step in (10, 20), key)
    for v in values:
        require(type(v) is int and 0 < v < 8 * step and v % step, key)
        require(row["position"] == ("midpoint" if v % step == step // 2 else "nonmidpoint"), key)
    size, (left, top, right, bottom), background, palette = GEOMETRY[split]
    path = folder / row["image_path"]
    require(row["image_path"] == f"images/{key}.png" and digest(path) == row["image_sha256"], key)
    require(row["color"] in palette, key)
    color = ImageColor.getrgb(row["color"])
    ink = ImageColor.getrgb(release.TEXT)
    with Image.open(path) as image:
        require(image.size == size and image.getpixel((0, 0)) == ImageColor.getrgb(background), key)
        # Verify the actual bar tops and the 13-pixel inner diameter of the line markers.
        for i, value in enumerate(values):
            x = left + round((i + .5) * ((right - left) / 5))
            y = bottom - round(value * ((bottom - top) / (8 * step)))
            # Test for text at the label anchor, independently of the manifest flag.
            label_ink = any(image.getpixel((x + dx, y + dy)) == ink
                            for dy in range(-25, -6) for dx in range(-18, 19))
            require(label_ink == row["value_labels"], f"unexpected annotation at {key}/{i}")
            if row["chart_type"] == "bar":
                require(image.getpixel((x, y)) == color and image.getpixel((x, y - 1)) != color, key)
            else:
                require(all((image.getpixel((x, y + j)) == color) == (abs(j) <= 6)
                            for j in range(-7, 8)), key)
    series = dict(zip(source.labels, values, strict=True))
    if row["task"] == "highest":
        high = low = ""
        answer = max(series, key=series.get)
    elif row["task"] == "difference":
        high, low = row["operand_labels"]
        require(row["operands"] == [series[high], series[low]] and series[high] > series[low], key)
        answer = series[high] - series[low]
    else:
        high, low = row["read_label"], ""
        answer = series[high]
    question = PROMPTS[split][row["task"]].format(high=high, low=low, unit=source.unit)
    require(row["question"] == question and row["expected"] == answer, key)
    require(row["unit"] == (None if row["task"] == "highest" else source.unit), key)
    return series


def check_pairs(rows):
    # The scorer validates pair membership, question and answer relations. No model is run.
    _, summary = evaluate(rows, {key: {"output": ""} for key in rows})
    for pair in summary["pairs"]["details"]:
        a, b = (rows[k] for k in pair["case_ids"])
        fixed = ("source_group", "template_family", "task", "position", "tick_step", "value_labels")
        require(all(a[f] == b[f] for f in fixed), a["pair_id"])
        change = a["pair_kind"] == "value_change"
        require((a["values"] != b["values"]) == change and (a["color"] == b["color"]) == change,
                a["pair_id"])
        require(sorted(a["values"]) == sorted(b["values"]), a["pair_id"])


def audit_split(root, split, info):
    folder = root / split
    require(info["seed"] == SEEDS[split], split)
    for name, sha in info["files_sha256"].items():
        require(digest(folder / name) == sha, name)
    path = folder / "manifest.jsonl"
    rows = read_cases(path)
    check_pairs(rows)
    if split == "train":
        require(Counter(r["task"] for r in rows.values()) == TRAIN_TASKS, "train task counts")
    n = len(rows)
    for field, levels in (("pair_kind", ("palette_change", "value_change")), ("value_labels", (True, False)),
                          ("chart_type", ("bar", "line")), ("position", ("midpoint", "nonmidpoint")),
                          ("tick_step", (10, 20))):
        require(Counter(r[field] for r in rows.values()) == {v: n // 2 for v in levels}, f"{split}: {field}")
    sources = {s.group: s for pool in SOURCES[split].values() for s in pool}
    series = {}
    for key, row in rows.items():
        source = sources[row["source_group"]]
        require(row["split"] == split and source in SOURCES[split][row["chart_type"]], key)
        series[key] = audit_chart(folder, row, source)
    inputs = list(rows.values())
    files = (("control-aux", "control"), ("operands-aux", "operands")) if split == "train" else (
        ("probes", "combined"),)
    for part, merged in files:
        aux = folder / f"{part}.jsonl"
        combined = folder / f"{merged}.jsonl"
        require(combined.read_bytes() == path.read_bytes() + aux.read_bytes(), merged)
        extra = read_cases(aux)
        require(len(extra) == 2 * sum(r["task"] == "difference" for r in rows.values()), part)
        # Both auxiliary labels must change values in a value pair and stay fixed in a palette pair.
        evaluate(extra, {key: {"output": ""} for key in extra})
        if split != "train":
            group_cases(rows, extra)
        for key, row in extra.items():
            parent, role = key.rsplit("-", 1)
            main, label = rows[parent], row["read_label"]
            require(main["task"] == "difference" and role in ("high", "low"), key)
            require(row["split"] == split and row["image_sha256"] == main["image_sha256"]
                    and row["image_path"] == main["image_path"] and row["unit"] == main["unit"], key)
            require(row["question"] == PROMPTS[split]["read"].format(high=label, unit=main["unit"])
                    and row["expected"] == series[parent][label], key)
            if part == "control-aux":
                require(label not in main["operand_labels"], key)
            else:
                require(label == main["operand_labels"][int(role == "low")], key)
        inputs.extend(extra.values())
    keys = {k: {r[k] for r in inputs} for k in FIELDS}
    require(len(keys["image_sha256"]) == n and keys["source_group"] == sources.keys(), split)
    require(len({(r["image_sha256"], r["question"]) for r in inputs}) == len(inputs), split)
    keys.update(series={tuple(r["values"]) for r in rows.values()}, geometry={GEOMETRY[split][:2]},
                title={s.title for s in sources.values()}, label={l for s in sources.values() for l in s.labels},
                prompt=set(PROMPTS[split].values()))
    require(len(keys["series"]) == 3 * n // 4, f"repeated series outside palette pairs in {split}")
    return keys, {
        "images": n, "pairs_per_kind": n // 4, "points_checked": n * 5,
        "tasks": dict(Counter(r["task"] for r in rows.values())), "extra_per_manifest": len(extra),
        "by_annotation": {
            name: {task: dict(Counter(r["position"] for r in rows.values()
                                      if r["value_labels"] == flag and r["task"] == task))
                   for task in TRAIN_TASKS}
            for name, flag in (("axis_only", False), ("annotated", True))
        },
    }


def verify(data, rebuild, preflight):
    require(data.resolve() != rebuild.resolve(), "supply separate render directories")
    def tree(root):
        return {p.relative_to(root): digest(p) for p in root.rglob("*") if p.is_file()}
    files = tree(data)
    require(len(files) == 180 and files == tree(rebuild), "builds differ or are incomplete")
    receipt = data / "data-receipt.json"
    info = json.loads(receipt.read_text(encoding="utf-8"))
    cpu = json.loads(preflight.read_text(encoding="utf-8"))
    for section in (info, cpu):
        for name, sha in section["sources_sha256"].items():
            require(digest(ROOT / name) == sha, name)
    for arm in ("control", "operands"):
        require(cpu["arms"][arm]["manifest_sha256"] == digest(data / "train" / f"{arm}.jsonl"), arm)
    require(cpu["same_case_image_task_order"] and cpu["supervised_tokens_operands_minus_control"] == 0,
            "training order or total supervision differs between arms")
    historical, history = archived()
    groups, summaries = {"history": historical}, {}
    for split in SEEDS:
        groups[split], summaries[split] = audit_split(data, split, info["splits"][split])
    overlap = {}
    for a, b in combinations(groups, 2):
        counts = {k: len(groups[a][k] & groups[b][k]) for k in groups[a] if k in groups[b]}
        require(not any(counts.values()), f"overlap {a}/{b}: {counts}")
        overlap[f"{a}/{b}"] = counts
    return {
        "version": "chart-vlm-difference-v3", "scope": "Data freeze only. No model predictions.",
        "data_receipt_sha256": digest(receipt), "preflight_sha256": digest(preflight),
        "sources_sha256": {p: digest(ROOT / p) for p in (*PINNED, Path(__file__).name)},
        "rebuild_identical_files": len(files), "history": history, "splits": summaries,
        "pairwise_intersections": overlap,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "rebuild", "preflight", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.data, args.rebuild, args.preflight)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(args.output, digest(args.output))


if __name__ == "__main__":
    main()
