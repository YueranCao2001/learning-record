"""Cross the old and translated *training* images with both adapters. Not a release test."""
import argparse
from collections import Counter
from hashlib import sha256 as digest
from pathlib import Path

from build_offset import PROJECT, ROOT, build, check, check_hash, load_json, sha256
from build_unit_shift import lines, read_cases
from offset_panels import FIXED
from score_operand_labels import parse
from train_offset import CONTROL, audit_offset
from train_unit_shift import prepare

DOMAINS = ("original", "translated")
MODELS = ("unit", "offset")
SUFFIXES = ("00", "10")


def fixtures(root):
    original = prepare()[2]["train"]
    updated = build(saved=load_json(root / "inputs.json"))[2]
    cases, manifest = {}, []
    for k, row in original.items():
        if row["task"] != "read" or row["value_labels"] or row["variant"] not in SUFFIXES:
            continue
        left, right = row, updated[k]
        check(left["question"] == right["question"] and left["expected"] != right["expected"], k)
        cases[k] = [left, right]
        for label, item in zip(DOMAINS, cases[k], strict=True):
            manifest.append(dict(case_id=label + "-" + k, image_path=label + "/" + Path(item["image_path"]).name,
                                 image_sha256=item["image_sha256"], question=item["question"]))
    check(len(cases) == 48 and len({r["image_sha256"] for r in manifest}) == 48, "diagnostic coverage")
    return cases, manifest


def make_data(root, source):
    audit_offset(root, False)
    _, manifest = fixtures(root)
    directory = root / "fit/data"
    directory.mkdir(parents=True, exist_ok=False)
    for label, folder in zip(DOMAINS, (source / "data/train", root / "data"), strict=True):
        target = directory / label
        target.mkdir()
        for row in manifest:
            if not row["image_path"].startswith(label + "/"):
                continue
            name = Path(row["image_path"]).name
            path = folder / "images" / name
            check_hash(path, row["image_sha256"])
            if not (target / name).exists():
                (target / name).write_bytes(path.read_bytes())
    for key, value in load_json(CONTROL)["artifact_sha256"].items():
        check_hash(source / "train/unit/adapter" / key, value)
    (directory / "manifest.jsonl").write_bytes(lines(manifest))


def changes(before, after, x, y):
    valid = x is not None and y is not None
    return dict(valid=valid, tracks=valid and y - x == after - before,
                unchanged=valid and x == y, both=x == before and y == after,
                aligned=valid and (y - x) * (after - before) > 0)


def stats(rows, arm):
    result = {}
    for j, domain in enumerate(DOMAINS):
        outputs = [(r["truth"][j], r[arm]["values"][j]) for r in rows]
        errors = [v - a for a, v in outputs if v is not None]
        result[domain] = dict(n=len(outputs), valid=len(errors), correct=errors.count(0),
                              mae=sum(map(abs, errors)) / len(errors) if errors else None)
    for field in ("valid", "tracks", "unchanged", "both", "aligned"):
        result[field] = sum(r[arm][field] for r in rows)
    return result


def score_fit(root, run, replay):
    cases, manifest = fixtures(root)
    receipt = load_json(ROOT / "micro/unit/run-receipt.json")
    inputs_hash = digest(lines(manifest)).hexdigest()
    if not replay:
        check_hash(root / "fit/data/manifest.jsonl", inputs_hash)
    report = dict(scope="Training probes only, one distractor state. Not used for selection.",
                  manifest_sha256=inputs_hash, source=sha256(Path(__file__)), files={})
    tables = {}
    for arm, train in zip(MODELS, (load_json(CONTROL), run), strict=True):
        folder = root / "fit" / arm
        ref = load_json(folder / "run-receipt.json")
        check(all(receipt[f] == ref[f] for f in FIXED if f not in ("cases", "manifest_sha256")), "inference")
        check(ref["adapter_sha256"] == train["artifact_sha256"] and ref["manifest_sha256"] == inputs_hash
              and ref["cases"] == len(manifest), "training probe identity")
        report["files"][arm] = [sha256(folder / f) for f in ("run-receipt.json", "predictions.jsonl")]
        tables[arm] = read_cases(folder / "predictions.jsonl")
        check(list(tables[arm]) == [r["case_id"] for r in manifest], "fit: missing prediction")
    rows = []
    for k, records in cases.items():
        truth = [r["expected"] for r in records]
        row = dict(id=k, truth=truth, step=records[0]["tick_step"], scene=records[0]["scene_id"])
        lengths = set()
        for arm in MODELS:
            observed = []
            for domain, record in zip(DOMAINS, records, strict=True):
                item = tables[arm][domain + "-" + k]
                lengths.add((item["input_tokens"], tuple(item["image_grid_thw"])))
                observed.append(parse(record, item["output"]))
            row[arm] = dict(values=observed, **changes(*truth, *observed))
        check(len(lengths) == 1, "mismatched probe grid or length")
        rows.append(row)
    check(len(Counter(r["scene"] for r in rows)) == 12, "training scenes")
    for arm in MODELS:
        report[arm] = stats(rows, arm)
    report["different"] = [d + "-" + k for d in DOMAINS for k in cases
                           if tables["unit"][d + "-" + k]["output"] != tables["offset"][d + "-" + k]["output"]]
    return report, lines(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--unit-work", type=Path, required=True)
    args = cli.parse_args()
    make_data(args.root, args.unit_work)
