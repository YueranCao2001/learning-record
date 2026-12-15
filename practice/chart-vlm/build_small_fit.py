"""Freeze a training-only memorization test using two independent chart changes."""
import argparse
import hashlib
import random
from itertools import product
from pathlib import Path

from build_offset import OUT, PROJECT, check, check_hash, encode, lines, load_json, sha256
from train_offset import prepare_offset

PLAN = PROJECT / "small-fit-protocol.json"
SCENES = ["train-point-%02d" % n for n in (2, 3, 5, 7, 9, 12, 13, 15)]
EPOCHS = (1, 2, 4)
SEED = 608
LR = 5e-7
FILES = ("build_small_fit.py", "build_offset.py", "train_offset.py", "train_numeric_context.py",
         "train_lora.py", "run_baseline.py", "offset-protocol.json")


def compare(a, b, differences):
    check(a.keys() == b.keys() and {k for k in a if a[k] != b[k]} == differences,
          "unexpected fields changed: " + a["case_id"])


def validate(rows, scenes):
    moving = []
    for sid in scenes:
        for loc in "01":
            left, right = (sid + "-" + loc + d for d in "01")
            a, b = rows[left], rows[right]
            changed = {"case_id", "pair_id", "image_path", "image_sha256", "variant"}
            compare(a, b, changed | {"values"})
            indices = [i for i, (x, y) in enumerate(zip(a["values"], b["values"], strict=True)) if x != y]
            check(indices == [a["labels"].index(a["distractor_label"])] and
                  a["distractor_label"] not in a["operand_labels"], "wrong distractor")
            for i, role in enumerate(("high", "low")):
                x, y = (rows[k + "-" + role] for k in (left, right))
                compare(x, y, changed)
                check(x["read_label"] == a["operand_labels"][i] and
                      a["values"][a["labels"].index(x["read_label"])] == x["expected"] and
                      (x["image_sha256"], y["image_sha256"]) == (a["image_sha256"], b["image_sha256"]),
                      "probe mismatch")
        for d in "01":
            u, v = (rows[sid + "-" + loc + d] for loc in "01")
            j = int(u["target_role"] == "low")
            delta = v["operands"][j] - u["operands"][j]
            check(abs(delta) == 1 and v["operands"][1-j] == u["operands"][1-j], "target movement")
            moving.append(dict(scene=sid, side="fit" if d == "0" else "control",
                               target=u["target_role"], delta=delta))
    return moving


def build():
    _, ref, pf, rows = prepare_offset(OUT / "inputs.json")
    groups = {}
    for k in sorted(rows):
        r = rows[k]
        if r["task"] == "difference" and r["variant"] == "00" and not r["value_labels"]:
            groups.setdefault((r["chart_type"], r["tick_step"], r["target_role"]), r["scene_id"])
    check(set(groups) == set(product(("bar", "line"), (10, 20), ("high", "low"))) and
          sorted(groups.values()) == SCENES, "scene selection changed")
    axes = validate(rows, SCENES)
    cases = {k: r for k, r in rows.items() if r["scene_id"] in SCENES and r["task"] == "read"}
    fit = {k: r for k, r in cases.items() if r["variant"][1] == "0"}
    check(len(cases) == 64 and len(fit) == len({r["image_sha256"] for r in cases.values()}) == 32
          and len({r["question"] for r in cases.values()}) == 16 and
          all(r["split"] == "train" and not r["value_labels"] for r in cases.values()), "unexpected selection")
    files = {"train.jsonl": lines(fit.values()), "combined.jsonl": lines(cases.values())}
    meta = dict(files={name: sha256(PROJECT / name) for name in FILES},
                inputs_sha256=sha256(OUT / "inputs.json"), scenes=SCENES, axes=axes,
                manifest_sha256={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
                train=dict(seed=SEED, lr=LR, epochs=list(EPOCHS), train_variants=["00", "10"],
                           mask="full_assistant_including_eos", answer_space=True,
                           initial=ref["parameter_sha256_before"]),
                decision=dict(primary="e4", descriptive=["e1", "e2"], baseline="base",
                              sides=["fit", "control"], require_strict_formatted_exact_gain_per_side=True,
                              max_new_invalid_per_side={"raw": 0, "formatted": 0},
                              diagnostic_only=True, release_candidate=False))
    return meta, files, cases, fit, ref, pf


def frozen():
    result = build()
    check(result[0] == load_json(PLAN), "protocol drift")
    return result


def order(fit):
    rng = random.Random(SEED)
    for _ in range(max(EPOCHS)):
        keys = list(fit)
        rng.shuffle(keys)
        yield from keys


def materialize(source, output):
    meta, files, cases, *_ = frozen()
    check_hash(source / "inputs.json", meta["inputs_sha256"])
    images = {r["image_path"]: r["image_sha256"] for r in cases.values()}
    for path, digest in images.items():
        check_hash(source / path, digest)
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    for path, digest in images.items():
        (output / path).write_bytes((source / path).read_bytes())
        check_hash(output / path, digest)
    for name, blob in files.items():
        (output / name).write_bytes(blob)
    print("Verified 8 scenes, 16 original images, 16 paired controls, 32 training rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    materialize(args.source, args.output)
