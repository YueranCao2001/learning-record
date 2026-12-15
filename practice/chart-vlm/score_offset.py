"""Audit the matched training run and reproduce all development and training diagnostics."""
import argparse
from collections import Counter
from pathlib import Path
import json

from build_offset import PROJECT, ROOT, check, check_hash, encode, load_json, sha256
from build_unit_shift import lines, read_cases
from offset_fit import score_fit
from offset_norms import summarize as summarize_updates
from offset_panels import ARMS, FIXED, evaluate_panels
from score_unit_shift import run_folders
from train_offset import PLAN, audit_offset

PIN = "5fab256a90297b26b7452bc74fd72a7c229ccaf14a2d8e302bf562ec23a85608"
OUTPUT_FIELDS = ("output", "input_tokens", "generated_tokens", "image_grid_thw")


def repeated(root):
    """A fresh model load; timings are intentionally excluded."""
    first, again = (root / name / "offset" for name in ("dev", "repeat"))
    a, b = [load_json(folder / "run-receipt.json") for folder in (first, again)]
    check(all(a[k] == b[k] for k in (*FIXED, "adapter_sha256")), "repeat configuration")
    left, right = [read_cases(folder / "predictions.jsonl") for folder in (first, again)]
    check(list(left) == list(right) and len(left) == 48 and all(
        all(left[k][f] == right[k][f] for f in OUTPUT_FIELDS) for k in left), "repeat output")
    return dict(equal=len(left), files={name: sha256(again / name) for name in
                                       ("run-receipt.json", "predictions.jsonl")})


def observe(row, name):
    item = row["outputs"][name]
    value = item["answer"]
    if item["strict"] not in ("correct", "wrong_numeric") or item["unit"] != row["unit"] or type(value) is not int:
        return None
    return value


def round_stats(rows, name):
    """Five-ending errors and nearest-five errors are different events."""
    records = [(r["expected"], observe(r, name)) for r in rows]
    valid = [(x, y) for x, y in records if y is not None]
    errors = [y - x for x, y in valid]
    off = [(x, y) for x, y in valid if x % 5]
    return dict(n=len(rows), valid=len(valid), invalid=len(rows) - len(valid),
                exact=errors.count(0), too_low=sum(e < 0 for e in errors), too_high=sum(e > 0 for e in errors),
                sum_abs=sum(map(abs, errors)), mae=sum(map(abs, errors)) / len(errors) if errors else None,
                signed_sum=sum(errors), off_total=sum(x % 5 != 0 for x, _ in records), off_valid=len(off),
                to_multiple_five=sum(y % 5 == 0 for x, y in off),
                to_nearest_five=sum(y == 5 * ((x + 2) // 5) for x, y in off),
                to_multiple_ten=sum(y % 10 == 0 for x, y in off))


def compare_probes(rows):
    subset = [r for r in rows if not r["value_labels"]]
    shared = [r for r in subset if all(observe(r, name) is not None for name in ARMS)]
    by_distance = {}
    for offset in range(-2, 3):
        items = [r for r in subset if (r["expected"] + 2) % 5 - 2 == offset]
        by_distance[str(offset)] = {name: round_stats(items, name) for name in ARMS}
    return dict(all_plain={name: round_stats(subset, name) for name in ARMS},
                common_valid={name: round_stats(shared, name) for name in ARMS}, by_distance=by_distance)


def changed_answers(root, split, files):
    compared = {}
    for label in ("main", "probes"):
        for row in map(json.loads, files[f"{split}-{label}.jsonl"].splitlines()):
            compared[row["case_id"]] = row
    previous = read_cases(run_folders(ROOT, split)["unit"] / "predictions.jsonl")
    current = read_cases(root / split / "offset/predictions.jsonl")
    check(list(previous) == list(current) and set(current) == set(compared), "lookup mismatch")
    result = []
    for k in previous:
        row = compared[k]
        old, new = (row["outputs"][arm] for arm in ("unit", "offset"))
        if previous[k]["output"] != current[k]["output"]:
            result.append(dict(split=split, case=k, expected=row["expected"], task=row["task"], probe=row["probe"],
                               labelled=row["value_labels"], old=old, new=new))
        else:
            check(old == new, "identical answers were scored differently")
    return result


def score(root, replay):
    check_hash(PLAN, PIN)
    train = audit_offset(root, replay)
    repeat = repeated(root)
    summary, files = evaluate_panels(root, train["artifact_sha256"])
    rounding, changed = {}, []
    for split in ("dev", "points", "micro"):
        probes = list(map(json.loads, files[split + "-probes.jsonl"].splitlines()))
        rounding[split] = compare_probes(probes)
        for arm in ARMS:
            metrics = summary[split][arm]["axis"]
            counts = rounding[split]["all_plain"][arm]
            check(counts["exact"] == metrics["probe_correct"] and
                  all(counts[key] == metrics["reads"][field] for key, field in
                      (("n", "total"), ("valid", "valid"), ("invalid", "invalid_count"),
                       ("sum_abs", "sum_abs"), ("mae", "mae"))),
                  "signed error reconciliation")
        changed.extend(changed_answers(root, split, files))
    report, table = score_fit(root, train, replay)
    files["fit.json"] = encode(report)
    files["fit-pairs.jsonl"] = table
    files["rounding.json"] = encode(rounding)
    files["changes.json"] = encode(dict(total=len(changed), counts=dict(Counter(x["split"] for x in changed)),
                                        changed=changed))
    summary.update(protocol=PIN, scorer=sha256(Path(__file__)), repeat=repeat,
                   update_norms_sha256=sha256(root / "update-norms.json"),
                   posthoc_update_comparison=summarize_updates(load_json(root / "update-norms.json"), train),
                   training_receipt=sha256(root / "train/offset/train-receipt.json"),
                   adapter=train["artifact_sha256"], fit_used_for_selection=False)
    files["summary.json"] = encode(summary)
    target = root / "scores"
    if not replay:
        target.mkdir(exist_ok=False)
    for name, contents in files.items():
        path = target / name
        if not replay:
            path.write_bytes(contents)
        check(path.read_bytes() == contents, "score drift: " + name)
    check({p.name for p in target.iterdir()} == set(files), "unexpected score files")
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    stats = score(args.root, args.replay)
    print("Original dev:", stats["dev_passed"], "/7. Better on plain micro:", stats["micro_ok"],
          "Eligible:", stats["eligible"])
