"""Frozen v41 exclusions. Read former public inputs only, with no model or image dependencies."""
import ast
from hashlib import sha256
from itertools import combinations
import json
from random import Random
import re

from build_sequence_v39 import historical_pairs
from point_overlap_v40 import historical_files
from transfer_layout_v19 import P, check, read, sha

D = P/"results"
EXTRA = (
    "2026-12-16/dual-v15/data/hint.jsonl",
    "2026-12-16/dual-v15/data/revisit.jsonl",
    "2026-12-16/dual-v15/wording/data/manifest.jsonl",
    "2026-12-17/palette-v28/pilot/given.jsonl",
    "2026-12-18/vision-v40/diagnostic/data/manifest.jsonl",
    "2026-12-18/vision-v40/transfer/data/combined.jsonl",
)
RECEIPT = D/"2026-12-10/offgrid-difference/data-receipt.json"
BUILDERS = ("dev", "release_data", "confirmation_data", "annotation_audit", "offgrid_difference",
            "difference_v2", "difference_v3", "fresh_v4", "fresh_v5", "gap_dev", "point_dev", "point_train")


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def vocabulary(builders):
    # Read legacy source literals without importing the original Pillow renderers.
    names, opened = set(), []
    for path in builders:
        for node in ast.walk(ast.parse(path.read_text("utf8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if re.fullmatch(r"[\u3400-\u9fff]{1,8}", node.value):
                    names.add(node.value)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "ChartPair":
                if len(node.args) >= 8:
                    opened.append([ast.literal_eval(arg) for arg in node.args])
    check(len(opened) == 8, "open chart catalogue drift")
    return names, opened


def legacy_pair(rng, row, version2):
    # Recover the five positions omitted from the v1/v2 manifests. The sampling
    # order mirrors build_release_data.make_pair and build_difference_v2.pair_values.
    task = row["task"]
    if version2:
        step = row["tick_step"]
        offsets = {"tick": [0], "midpoint": [step//2],
                   "nonmidpoint": [x for x in range(1, step) if x != step//2]}[row["position"]]
        values = [b*step + rng.choice(offsets) for b in rng.sample(range(1, 7), 5)]
    else:
        step = 20 if row["value_labels"] else 10
        top = int(re.search(r"(\d+)(?:-labels)?$", row["template_family"])[1])
        values = rng.sample(range(step, top, step), 5)
    order = sorted(range(5), key=values.__getitem__)
    lo = None
    if task == "difference" and version2:
        lo, hi, other = sorted(rng.sample(order, 3), key=values.__getitem__)
        if rng.randrange(2):
            hi, other = other, hi
    elif task == "difference":
        lo = rng.choice(order[:2])
        hi, other = rng.sample(order[2:], 2)
    elif task == "highest":
        hi, other = order[-1], rng.choice(order[:-1])
    else:
        check(task == "read", "unknown old task")
        hi, other = rng.sample(order if version2 else range(5), 2)
    second = values.copy()
    if row["pair_kind"] == "value_change":
        second[hi], second[other] = values[other], values[hi]
    return values, second, hi, lo


def recover(groups, opened):
    """Recover older rows using fixed seeds. Never take an answer from predictions."""
    baseline = groups[D/"2026-12-08/open-baseline/manifest.jsonl"]
    for index, spec in enumerate(opened):
        original, question, task, indices = spec[4:8]
        for row, data in zip(baseline[2*index:2*index+2], (original, spec[8] if len(spec)>8 else original), strict=True):
            check(row["question"] == question, "open prompt changed")
            row["values"] = data
            if task == "increase":
                row["operands"] = [data[indices[1]], data[indices[0]]]
                check(row["expected"] == row["operands"][0]-row["operands"][1], "old increase changed")
    for v2, seeds in ((False, {"train": 30818, "holdout": 71203, "confirmation": 531047}),
                      (True, {"train": 121401, "dev": 121402, "holdout": 121403})):
        for split, seed in seeds.items():
            path = (D/f"2026-12-14/v2/data/{split}/manifest.jsonl" if v2 else
                    D/f"2026-12-08/release/{split}-manifest.jsonl")
            rng, records, figures = Random(seed), groups[path], set()
            for a, b in zip(records[::2], records[1::2], strict=True):
                while True:
                    values, second, hi, lo = legacy_pair(rng, a, v2)
                    if split != "confirmation":
                        break
                    pair = {(a["source_group"], a["template_family"], tuple(data), color)
                            for data, color in ((values, False), (second, a["pair_kind"] == "palette_change"))}
                    if figures.isdisjoint(pair):
                        figures.update(pair)
                        break
                for row, data in ((a, values), (b, second)):
                    row["values"] = data
                    if lo is not None:
                        nums = [data[hi], data[lo]]
                        check(row.get("operands", nums) == nums and row["expected"] == nums[0]-nums[1],
                              "old difference changed")
                        row["operands"] = nums
                    elif row["task"] == "read":
                        check(row["expected"] == data[hi], "old read changed")
    rng = Random(2026120901)
    records = groups[D/"2026-12-09/annotation-audit/manifest.jsonl"]
    for i in range(0, len(records), 6):
        step = records[i]["tick_step"]
        data = rng.sample(range(step, step*8, step), 5)
        hi, lo = sorted(rng.sample(data, 2), reverse=True)
        for r in records[i:i+6]:
            r["values"] = data
            check(r["expected"] == {"operand_high": hi, "operand_low": lo, "difference": hi-lo}[r["task"]],
                  "old annotation changed")
    details = json.loads(RECEIPT.read_bytes())["scenario_details"]
    mapping = {s["scenario_id"]: s["values"] for s in details}
    for q in groups[RECEIPT.parent/"manifest.jsonl"]:
        q["values"] = mapping[q["scenario_id"]]


def capacities(blocked, top):
    """Availability before layout, rendering and joint allocation, for gaps 1..8."""
    return [sum((hi, hi-gap) not in blocked for hi in range(gap+1, top)) for gap in range(1, 9)]


def inventory():
    paths = sorted(set(historical_files()) | {D/name for name in EXTRA})
    builders = [P/f"build_{name}.py" for name in BUILDERS]
    sources = {f.relative_to(P).as_posix(): sha(f) for f in [*paths, RECEIPT, *builders]}
    groups = {f: read(f) for f in paths}
    labels, opened = vocabulary(builders)
    recover(groups, opened)
    rows = [q for group in groups.values() for q in group]
    by_image = {}
    for q in rows:
        if "values" in q:
            values = tuple(q["values"])
            check(len(values) in (4, 5) and all(type(v) is int for v in values), "bad series")
            check(by_image.setdefault(q["image_sha256"], values) == values, "conflicting image values")
        for key in ("read_label", "distractor_label", "label", "expected"):
            if isinstance(q.get(key), str):
                labels.add(q[key])
        for key in ("operand_labels", "labels"):
            labels.update(q.get(key, []))
        labels.update(re.findall(r"[「『]([^」』]+)[」』]", q["question"]))
    images = {q["image_sha256"] for q in rows}
    check(set(by_image) == images, "uncovered historical image")
    series = {v for v in by_image.values() if len(v) == 5}
    asked = historical_pairs(rows)
    visible = {pair for values in set(by_image.values())
               for pair in combinations(sorted(values, reverse=True), 2)}
    visible.update(asked)
    protected = set()
    for path, data in groups.items():
        rel = path.relative_to(D).as_posix()
        if any(tag in rel for tag in ("holdout", "/confirmation", "/dev/", "/sequence-v39/", "/vision-v40/")):
            for q in data:
                protected.update(combinations(sorted(by_image[q["image_sha256"]], reverse=True), 2))
    targets = asked | protected
    check(targets <= visible, "target coverage")
    sets = dict(visible=visible, targets=targets, labels=labels, series=series, images=images)
    audit = dict(cutoff="2026-12-18", manifest_count=len(paths), rows=len(rows), sources_sha256=digest(sources),
                 requested_pairs=len(asked), protected_pairs=len(protected),
                 counts={k:len(v) for k,v in sets.items()}, hashes={k:digest(sorted(v)) for k,v in sets.items()},
                 available_by_gap={str(top):{"visible":capacities(visible, top), "targets":capacities(targets, top)}
                                   for top in (80,160)})
    return visible, targets, labels, series, images, audit
