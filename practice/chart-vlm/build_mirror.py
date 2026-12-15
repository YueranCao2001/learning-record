"""Exchange which member of each pair is trained, preserving the original schedule."""
import argparse
import hashlib
from pathlib import Path

from build_offset import OUT, PROJECT, check, check_hash, encode, lines, load_json, sha256
from build_small_fit import PLAN as ORIGINAL_PLAN, frozen as original, order
from build_unit_shift import source
from train_offset import prepare_offset

PREVIOUS = OUT.parent / "small-fit"
PLAN = PROJECT / "mirror-protocol.json"
STAGES = ("e1", "e2", "e4")
PINNED = ("build_mirror.py", "train_mirror.py", "build_small_fit.py", "train_small_fit.py",
          "score_small_fit.py", "small_fit_metrics.py", "small_rain.py", "run_baseline.py",
          "train_numeric_context.py", "train_lora.py", "build_release_data.py")


def other(key):
    scene, variant, role = key.rsplit("-", 2)
    check(variant in ("00", "01", "10", "11") and role in ("high", "low"), "bad probe id")
    return f"{scene}-{variant[0]}{1-int(variant[1])}-{role}"


def paired():
    meta, files, cases, fit, ref, pf = original()
    new = {other(k): cases[other(k)] for k in fit}
    check(set(new).isdisjoint(fit) and set(cases) == new.keys() | fit.keys(), "incomplete swap")
    check(len({r["image_sha256"] for r in new.values()}) == 16, "wrong new train images")
    ref_run = load_json(PREVIOUS / "train/train-receipt.json")
    steps = [s["case_id"] for s in ref_run["step_logs"]]
    check(list(order(fit)) == steps and list(order(new)) == [other(k) for k in steps], "schedule drift")
    for k, v in fit.items():
        w = new[other(k)]
        diff = {key for key in v if v[key] != w[key]}
        check(diff == {"case_id", "pair_id", "variant", "image_path", "image_sha256"} and
              v["variant"][1] == "0" and w["variant"][1] == "1", "training content drift")
    files = {**files, "train.jsonl": lines(new.values())}
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    check(hashes["combined.jsonl"] == meta["manifest_sha256"]["combined.jsonl"], "test set drift")
    mirror = dict(origin=sha256(ORIGINAL_PLAN), reference=sha256(PREVIOUS / "train/train-receipt.json"),
                  scripts={k: sha256(PROJECT / k) for k in PINNED}, manifest_sha256=hashes,
                  train=dict(meta["train"], train_variants=["01", "11"]), decision=meta["decision"],
                  physical_sides={"A": ["00", "10"], "B": ["01", "11"]},
                  mapping={k: other(k) for k in fit},
                  scope="Previous model trains on A, mirror trains on B. Use the same physical sides.",
                  diagnostics=["target movement", "fixed point stability", "four May anchors",
                               "repeat prior rain grid excluding four anchors from the new-image count"])
    return mirror, files, cases, new, ref, pf


def frozen():
    result = paired()
    check(result[0] == load_json(PLAN), "mirror inputs changed")
    return result


def pixels(data, cases, fit):
    from PIL import Image, ImageChops, ImageDraw

    scenes = {r["scene_id"]: r for r in source("train")[0]["scenes"]}
    rows = prepare_offset(OUT / "inputs.json")[3]
    evidence = {}
    for k in fit:
        if not k.endswith("-high"):
            continue
        left, right = other(k).rsplit("-", 1)[0], k.rsplit("-", 1)[0]
        a, b = rows[left], rows[right]
        layout = scenes[a["scene_id"]]["layout"]
        x0, y0, x1, y1 = layout["plot"]
        step = (x1 - x0) / len(a["labels"])
        scale = (y1 - y0) / layout["top_tick"]
        j = a["labels"].index(a["distractor_label"])
        check([i for i, v in enumerate(a["values"]) if v != b["values"][i]] == [j], "not isolated")
        mask = Image.new("L", tuple(layout["size"]), 0)
        draw = ImageDraw.Draw(mask)
        for row in (a, b):
            pts = [(x0 + round((i+0.5)*step), y1-round(v*scale)) for i, v in enumerate(row["values"])]
            x, y = pts[j]
            if row["chart_type"] == "bar":
                draw.rectangle((x-32, y, x+32, y1-1), fill=255)
            else:
                draw.line(pts[max(0, j-1):j+2], width=5, fill=255)
                draw.ellipse((x-7, y-7, x+7, y+7), fill=255)
        with Image.open(data / cases[other(k)]["image_path"]) as u, Image.open(data / cases[k]["image_path"]) as v:
            check(u.size == v.size == mask.size and u.mode == v.mode == "RGB", "image metadata")
            diff = ImageChops.difference(u, v)
            changed = Image.new("L", u.size)
            for band in diff.split():
                changed = ImageChops.lighter(changed, band)
            check(changed.getbbox() and not ImageChops.subtract(changed, mask).getbbox(),
                  "pixels changed outside the moved mark and incident segments")
            evidence[left] = dict(B=right, chart=a["chart_type"], label=a["distractor_label"],
                                  values=[a["values"][j], b["values"][j]], bbox=list(changed.getbbox()),
                                  changed=sum(changed.histogram()[1:]), outside=0)
    check(len(evidence) == 16, "missing pixel pairs")
    return evidence


def build(data, root):
    plan, files, cases, fit, *_ = frozen()
    for r in cases.values():
        check_hash(data / r["image_path"], r["image_sha256"])
    evidence = pixels(data, cases, fit)
    dest = root / "data"
    (dest / "images").mkdir(parents=True, exist_ok=False)
    for path, digest in {r["image_path"]: r["image_sha256"] for r in cases.values()}.items():
        (dest / path).write_bytes((data / path).read_bytes())
        check_hash(dest / path, digest)
    for name, content in files.items():
        (dest / name).write_bytes(content)
    (root / "pixels.json").write_bytes(encode(evidence))
    print("Verified 16 changed images, 32 paired questions and 128 mapped training steps.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.root)
