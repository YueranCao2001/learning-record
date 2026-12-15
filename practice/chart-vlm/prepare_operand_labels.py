"""Prepare direct-answer manifests for partially annotated variants of the same plain charts."""
import argparse
from pathlib import Path
from build_unit_shift import PROJECT, lines
from run_digit_shift import check, check_hash, load_json, sha256, sources

PLAN = PROJECT / "operand-labels-protocol.json"
MODES = ("target", "fixed", "both", "other")


def indices(row):
    a, b = [row["labels"].index(name) for name in row["operand_labels"]]
    if row["target_role"] == "low":
        a, b = b, a
    nuisance = row["labels"].index(row["distractor_label"])
    rest = sorted(set(range(5)) - {a, b, nuisance})
    check(len(rest) == 2, "bad control labels")
    return dict(target=[a], fixed=[b], both=sorted([a, b]), other=rest)


def manifests(meta):
    plan = load_json(PLAN)
    for name, digest in plan["files"].items():
        check_hash(PROJECT / name, digest)
    check(tuple(plan["modes"]) == MODES, "modes changed")
    _, cases, refs, free = sources()
    images = {k: v for k, v in cases.items() if v["task"] == "difference" and not v["value_labels"]}
    check(set(images) == set(meta["images"]) and len(images) == 24, "chart selection")
    main = []
    for k, row in images.items():
        record = meta["images"][k]
        check(record["original"] == row["image_sha256"] and record["indices"] == indices(row), "labels")
        check(len(set(record[m] for m in (*MODES, "original"))) == 5, "duplicate variants")
        for mode in MODES:
            main.append(dict(case_id=k + "-" + mode, image_path=mode + "/" + k + ".png",
                             image_sha256=record[mode], question=row["question"]))
    # One preselected paired move per scene per mode. Repeat each endpoint in reverse order.
    repeat = [r for r in reversed(main) if r["case_id"].split("-")[3] in ("00", "10")]
    check((len(main), len(repeat)) == (96, 32), "repeat selection")
    return images, refs, free, {"run": main, "repeat": repeat}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    args = parser.parse_args()
    check_hash(args.data / "labels.json", load_json(PLAN)["labels_sha256"])
    _, refs, _, listings = manifests(load_json(args.data / "labels.json"))
    for name, value in refs["unit"]["adapter_sha256"].items():
        check_hash(args.adapter / name, value)
    for kind, records in listings.items():
        for r in records:
            check_hash(args.data / r["image_path"], r["image_sha256"])
        with (args.data / (kind + ".jsonl")).open("xb") as out:
            out.write(lines(records))
        print(kind, len(records), sha256(args.data / (kind + ".jsonl")))
