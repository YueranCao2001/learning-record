"""Replace eight v3 training pairs with sub-tick gaps and build a separate diagnostic set."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import platform

import PIL

import build_gap_dev as fresh
from build_difference_v3 import GEOMETRY, ROOT, SOURCES, digest, write_rows
from build_release_data import Layout, render
from score_dev import evaluate, read_cases
from score_difference_v2 import check_probes
from verify_data_v3 import audit_chart, check_pairs, require


V3 = ROOT / "results/2026-12-14/v3"
# For value pairs, the other two labelled items exchange places with the targets in variant b.
# Preserve question text, answer digit counts for individual reads, and off-centre positions.
TARGETS = {
    3: ((39, 33),), 4: ((108, 96),),
    5: ((81, 74), (113, 96)), 6: ((34, 31), (64, 56)),
    9: ((117, 99), (107, 96)), 10: ((48, 42), (23, 16)),
    15: ((33, 29),),
    16: ((87, 74),),
}
ARMS = ("control", "operands")


def train(folder, font):
    source_dir = V3 / "data/train"
    receipt = json.loads((V3 / "data/data-receipt.json").read_text(encoding="utf-8"))
    require(digest(font) == receipt["font_sha256"], "use the original font")
    main = read_cases(source_dir / "manifest.jsonl")
    aux = {arm: read_cases(source_dir / f"{arm}-aux.jsonl") for arm in ARMS}
    for name, sha in receipt["splits"]["train"]["files_sha256"].items():
        if name not in ("control.jsonl", "operands.jsonl"):
            require(digest(source_dir / name) == sha, name)
    (folder / "images").mkdir(parents=True)
    pool = {s.group: s for items in SOURCES["train"].values() for s in items}
    size, plot, background, _ = GEOMETRY["train"]
    updates, strata = {}, Counter()
    for key, row in main.items():
        source = pool[row["source_group"]]
        step = row["tick_step"]
        pair = int(row["pair_id"].rsplit("-", 1)[1])
        changed = pair in TARGETS
        values = row["values"]
        if changed:
            require(row["task"] == "difference" and row["position"] == "nonmidpoint"
                    and (row["expected"] >= step or key == "v3-train-10-b"), key)
            targets = TARGETS[pair]
            swap = row["pair_kind"] == "value_change"
            require(len(targets) == 1 + int(swap), key)
            high, low = targets[int(swap and key.endswith("-b"))]
            updates[key] = {"before": row["operands"], "after": [high, low]}
            require(0 < high - low < step, key)
            for label, value in zip(row["operand_labels"], (high, low), strict=True):
                values[source.labels.index(label)] = value
            if swap:
                for role, v in zip(("high", "low"), targets[int(key.endswith("-a"))], strict=True):
                    label = aux["control"][f"{key}-{role}"]["read_label"]
                    values[source.labels.index(label)] = v
            row.update(operands=[high, low], expected=high - low)
            strata.update([(row["chart_type"], row["value_labels"], step)])
        layout = Layout(row["template_family"], size, plot, step, step * 8,
                        row["value_labels"], step == 20, background)
        path = folder / row["image_path"]
        render(path, row["chart_type"], source, layout, values, row["color"], font)
        sha = digest(path)
        require((sha != row["image_sha256"]) == changed, f"unexpected image drift: {key}")
        row["image_sha256"] = sha
        series = audit_chart(folder, row, source)
        if row["task"] == "difference":
            for arm, role in product(ARMS, ("high", "low")):
                item = aux[arm][f"{key}-{role}"]
                value = series[item["read_label"]]
                require(len(str(item["expected"])) == len(str(value)), f"read digit drift: {key}")
                item.update(image_sha256=sha, expected=value)
    require(len(updates) == 16 and len(strata) == 8 and set(strata.values()) == {2}, "replacement imbalance")
    check_pairs(main)
    check_probes(main, aux["operands"])
    require(len({row["image_sha256"] for row in main.values()}) == len(main) == 96, "duplicate training image")
    hashes = {"manifest.jsonl": write_rows(folder / "manifest.jsonl", main.values())}
    for name, rows in aux.items():
        evaluate(rows, {k: {"output": ""} for k in rows})
        part = f"{name}-aux.jsonl"
        merged = f"{name}.jsonl"
        hashes[part] = write_rows(folder / part, rows.values())
        hashes[merged] = write_rows(folder / merged, [*main.values(), *rows.values()])
    short = [r for r in main.values() if r["task"] == "difference" and r["expected"] < r["tick_step"]]
    require(len(short) == 17 and sum(not r["value_labels"] for r in short) == 9, "gap allocation")
    return {"files_sha256": hashes, "main": len(main), "modified": updates, "unchanged_images": 80,
            "short": len(short), "axis_only_short": 9, "by_task": dict(Counter(r["task"] for r in main.values()))}


def audit_dev(output):
    folder = output / "fresh"
    cases, probes = (read_cases(folder / name) for name in ("manifest.jsonl", "probes.jsonl"))
    check_probes(cases, probes)
    _, pairs = evaluate(cases, {k: {"output": ""} for k in cases})
    for pair in pairs["pairs"]["details"]:
        a, b = (cases[k] for k in pair["case_ids"])
        require(sum(i != j for i, j in zip(a["values"], b["values"], strict=True)) == 1, a["pair_id"])
        require(all(a[k] == b[k] for k in ("color", "tick_step", "source_group", "template_family")), a["pair_id"])
        if a["task"] == "difference":
            require((a["expected"] < a["tick_step"]) != (b["expected"] < b["tick_step"]), a["pair_id"])
    prior = []
    for path in (V3 / "data/train", V3 / "data/dev", output / "train"):
        names = ["manifest", "probes"] if path.name == "dev" else ["manifest", "control-aux", "operands-aux"]
        for name in names:
            prior.extend(read_cases(path / f"{name}.jsonl").values())
    new = [*cases.values(), *probes.values()]
    counts = {}
    for field in ("image_sha256", "question", "source_group", "template_family", "values"):
        def selected(rows):
            return {tuple(r[field]) if field == "values" else r[field] for r in rows if field in r}
        counts[field] = len(selected(prior) & selected(new))
    sources = [s for split in ("train", "dev") for group in SOURCES[split].values() for s in group]
    counts["labels"] = len({x for s in sources for x in s.labels} & {x for s in fresh.SOURCES for x in s.labels})
    counts["title"] = len({s.title for s in sources} & {s.title for s in fresh.SOURCES})
    require(not any(counts.values()), f"fresh diagnostics overlap earlier train or dev: {counts}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--font", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    training = train(args.output / "train", args.font)
    diagnostic = fresh.build_dev(args.output / "fresh", args.font)
    receipt = {
        "python": platform.python_version(), "pillow": PIL.__version__, "font_sha256": digest(args.font),
        "sources_sha256": {name: digest(ROOT / name) for name in (
            "build_gap_data.py", "build_gap_dev.py", "build_difference_v3.py", "build_difference_v2.py",
            "build_release_data.py", "verify_data_v3.py", "score_dev.py", "score_difference_v2.py")},
        "splits": {"train": training, "fresh": diagnostic},
        "fresh_intersections_with_original_train_dev_and_modified_train": audit_dev(args.output),
    }
    path = args.output / "data-receipt.json"
    path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(path, digest(path))


if __name__ == "__main__":
    main()
