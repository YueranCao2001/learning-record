"""Rebuild one-unit shifts from the archived training and development anchors."""

import argparse
import hashlib
import json
from pathlib import Path

from score_numeric_context import ARCHIVE, DATA, PROJECT, check, check_hash, check_probes, load_json, read_cases, sha256
from train_numeric_context import reference_data

ROOT = PROJECT / "results/2026-12-15/unit-shift"
SPECS = {
    "train": (ARCHIVE / "data/data-receipt.json", "77dca95b52ef1f72d21db268e1fbd8b2d75448f3e3bd1d438092616f0e5f78f5"),
    "micro": (DATA["points"] / "data-receipt.json", "f88676abd48dc5cc16b331de912bfe5d6c8d21523f38392d9bb6c6d6bf266085"),
}
# score_dev validates the structure of two-case groups. Actual contrasts use the
# factorial coordinates, never the secondary grouping required by that parser.
PAIRS = {"00": 0, "10": 0, "01": 1, "21": 1, "11": 2, "20": 2}


def lines(rows):
    return b"".join((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode() for r in rows)


def source(split):
    path, digest = SPECS[split]
    check_hash(path, digest)
    spec = load_json(path)
    if split == "train":
        base = reference_data()[2]
    else:
        for file in ("manifest.jsonl", "probes.jsonl"):
            check_hash(path.parent / file, spec["files_sha256"][file])
        base = read_cases(path.parent / "manifest.jsonl") | read_cases(path.parent / "probes.jsonl")
    return spec, base


def position(value, step):
    return "tick" if value % step == 0 else "midpoint" if 2 * value % step == 0 else "nonmidpoint"


def variant(scene, base, kind, split):
    t, d = map(int, kind)
    sid = scene["scene_id"]
    key = sid + "-0" + str(d)
    anchor = base[key]
    high, low, other = scene["indices"]
    target = high if scene["target_role"] == "high" else low
    values = scene["original"].copy()
    values[other] += d * scene["distractor_shift"]
    check(values == anchor["values"] and anchor["color"] == scene["color"], "anchor mismatch")
    delta = (0, 1, -1)[t]
    values[target] += delta if target == high else -delta
    layout = scene["layout"]
    top, bottom = layout["plot"][1::2]
    scale = (bottom - top) / layout["top_tick"]
    y = lambda v: bottom - round(v * scale)
    coords = [y(v) for v in values]
    check(len(set(values)) == 5 and min(values) > 0 and max(values) < layout["top_tick"], "value bounds")
    check(values[high] > values[low] and values[high] - values[low] == anchor["expected"] + delta,
          "wrong difference")
    if split == "train":
        check(t < 2 and (1 if target == high else -1) * scene["target_shift"] > 0, "training direction")
        pair = d
    else:
        sid = sid.replace("point-dev-", "unit-dev-")
        pair = PAIRS[kind]
    main = sid + "-" + kind
    common = dict(scene_id=sid, variant=kind, position=position(values[target], layout["step"]),
                  image_path=f"images/{main}.png")
    items = []
    for suffix, value in (("", values[high] - values[low]), ("-high", values[high]), ("-low", values[low])):
        row = dict(base[key + suffix], **common, case_id=main + suffix,
                   pair_id=f"{sid}-{pair}{suffix}", expected=value)
        if not suffix:
            row.update(values=values, operands=[values[high], values[low]])
        items.append(row)
    geometry = dict(y=coords, target=target, dy=coords[target] - y(anchor["values"][target]),
                    position=common["position"])
    return items, geometry


def generate(split, output=None, font=None, receipt=None):
    spec, base = source(split)
    if output is not None:
        import PIL
        from PIL import Image, ImageColor
        from build_release_data import Source, Layout, render
        check(PIL.__version__ == spec["pillow"], "wrong Pillow")
        check_hash(font, spec["font_sha256"])
        check_hash(PROJECT / "build_release_data.py", spec["sources_sha256"]["build_release_data.py"])
        (output / "images").mkdir(parents=True, exist_ok=False)
    charts, probes, records = {}, {}, {}
    for scene in spec["scenes"]:
        for kind in ("00", "01", "10", "11") + (("20", "21") if split == "micro" else ()):
            items, geo = variant(scene, base, kind, split)
            row = items[0]
            key = row["case_id"]
            if output is not None:
                layout = Layout(**scene["layout"])
                image = output / row["image_path"]
                render(image, scene["chart_type"], Source(**scene["source"]), layout,
                       row["values"], scene["color"], font)
                digest = sha256(image)
                with Image.open(image) as im:
                    left, _, right, _ = layout.plot
                    step = (right - left) / 5
                    color = ImageColor.getrgb(scene["color"])
                    for i, center in enumerate(geo["y"]):
                        x = left + round((i + .5) * step)
                        if scene["chart_type"] == "bar":
                            check(im.getpixel((x, center)) == color and im.getpixel((x, center - 1)) != color,
                                  "bar coordinate")
                        else:
                            check(all(im.getpixel((x, center + dy)) == color for dy in range(-6, 7))
                                  and all(im.getpixel((x, center + dy)) != color for dy in (-7, 7)),
                                  "line coordinate")
            else:
                digest = receipt["images"][key]["sha256"]
            if kind[0] == "0":
                check(digest == row["image_sha256"] and not geo["dy"], f"anchor drift {key}")
            else:
                check(1 <= abs(geo["dy"]) <= 4 and digest != row["image_sha256"], f"invisible shift {key}")
            records[key] = dict(geo, sha256=digest)
            for item in items:
                item["image_sha256"] = digest
            charts[key] = row
            probes.update({v["case_id"]: v for v in items[1:]})
    check_probes(charts, probes)
    check(len(charts) == len({r["image_sha256"] for r in charts.values()}) ==
          (64 if split == "train" else 48), "duplicate charts")
    files = {"manifest.jsonl": lines(charts.values()), "probes.jsonl": lines(probes.values())}
    files["combined.jsonl"] = files["manifest.jsonl"] + files["probes.jsonl"]
    evidence = dict(images=records, files={k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
    if output is not None:
        for name, content in files.items():
            (output / name).write_bytes(content)
    else:
        check(evidence == receipt, f"inconsistent {split} records")
    return charts | probes, evidence


def build(output=None, font=None, receipt=None):
    rows, meta = {}, {}
    for split in SPECS:
        rows[split], meta[split] = generate(split, output / split if output else None, font,
                                           receipt[split] if receipt else None)
    development = list(rows["micro"].values())
    for path in DATA.values():
        for file in ("manifest.jsonl", "probes.jsonl"):
            development.extend(read_cases(path / file).values())
    for key in ("question", "source_group", "image_sha256", "template_family", "values"):
        def signatures(items):
            return {tuple(r[key]) if key == "values" else r[key] for r in items if key in r}
        check(not signatures(rows["train"].values()) & signatures(development), f"overlap: {key}")
    meta.update(builder_sha256=sha256(Path(__file__)), sources={k: v[1] for k, v in SPECS.items()})
    if output:
        (output / "inputs.json").write_bytes((json.dumps(meta, indent=1) + "\n").encode())
    else:
        check(meta == receipt, "changed receipt")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check(not args.output.exists(), "use a new output directory")
    build(args.output, args.font)
    print("Verified 112 training/development images:", sha256(args.output / "inputs.json"))
