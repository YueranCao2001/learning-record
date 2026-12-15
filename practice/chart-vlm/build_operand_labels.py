"""Add labels to selected columns of the frozen unlabelled development images."""

import argparse
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path

from build_unit_shift import PROJECT, check, check_hash, sha256, source
from train_unit_shift import prepare


MODES = ("target", "fixed", "both", "other")


def indices(row):
    labels = row["labels"]
    high, low = [labels.index(name) for name in row["operand_labels"]]
    distractor = labels.index(row["distractor_label"])
    check(len(set(labels)) == 5 and len({high, low, distractor}) == 3, "invalid column roles")
    check(row["target_role"] in ("high", "low"), "invalid movement role")
    target, fixed = (high, low) if row["target_role"] == "high" else (low, high)
    return dict(target=[target], fixed=[fixed], both=sorted([high, low]),
                other=sorted(set(range(5)) - {high, low, distractor}))


def render_case(path, row, scene, font, output):
    from PIL import Image, ImageChops, ImageDraw
    from build_release_data import Layout, Source, TEXT, get_font, render

    key = row["case_id"]
    layout, src = Layout(**scene["layout"]), Source(**scene["source"])
    check(not layout.annotate and src.labels == row["labels"] and row["split"] == "dev", key)
    check_hash(path, row["image_sha256"])
    original, annotated = BytesIO(), BytesIO()
    for stream, enabled in ((original, False), (annotated, True)):
        render(stream, scene["chart_type"], src, replace(layout, annotate=enabled),
               row["values"], scene["color"], font)
    check(original.getvalue() == path.read_bytes(), f"original render mismatch: {key}")
    base, full = Image.open(original), Image.open(annotated)
    diff = ImageChops.difference(base, full)
    left, top, right, bottom = layout.plot
    step = (right - left) / 5
    scale = (bottom - top) / layout.top_tick
    style = dict(font=get_font(font, 17), anchor="mm", stroke_width=2)
    boxes, centers, counts = [], [], []
    draw = ImageDraw.Draw(base)
    for i, value in enumerate(row["values"]):
        x = left + round((i + .5) * step)
        y = bottom - round(value * scale) - 15
        centers.append((x, y))
        box = draw.textbbox((x, y), str(value), **style)
        a, b = left + round(i * step), left + round((i + 1) * step)
        check(a <= box[0] < box[2] <= b and 0 <= box[1] < box[3] <= bottom, f"label bounds: {key}")
        column = diff.crop((a, 0, b, base.height))
        changed = column.getbbox()
        check(changed and changed[0] + a >= box[0] and changed[2] + a <= box[2]
              and changed[1] >= box[1] and changed[3] <= box[3], f"out-of-box change: {key}/{i}")
        boxes.append(box)
        counts.append(sum(pixel != (0, 0, 0) for pixel in diff.crop(box).get_flattened_data()))
        diff.paste((0, 0, 0), box)
    check(diff.getbbox() is None and min(counts) > 0, f"unexplained changes: {key}")
    item = dict(original=row["image_sha256"], indices=indices(row), boxes=boxes, changed_pixels=counts)
    for mode, selected in item["indices"].items():
        result, reference = base.copy(), base.copy()
        direct = ImageDraw.Draw(reference)
        for i in selected:
            result.paste(full.crop(boxes[i]), boxes[i])
            direct.text(centers[i], str(row["values"][i]), fill=TEXT, stroke_fill=layout.background, **style)
        dest = output / mode / (key + ".png")
        result.save(dest, format="PNG")
        with Image.open(dest) as saved:
            check(saved.tobytes() == reference.tobytes(), f"unexpected changes: {key}/{mode}")
        item[mode] = sha256(dest)
    return item


def build(data, font, output):
    import PIL

    spec, _ = source("micro")
    check(PIL.__version__ == spec["pillow"], "wrong Pillow")
    check_hash(font, spec["font_sha256"])
    check_hash(PROJECT / "build_release_data.py", spec["sources_sha256"]["build_release_data.py"])
    scenes = {s["scene_id"].replace("point-dev-", "unit-dev-"): s for s in spec["scenes"]}
    cases = {k: r for k, r in prepare()[2]["micro"].items() if r["task"] == "difference" and not r["value_labels"]}
    check(len(cases) == 24, "expected 24 unlabelled charts")
    output.mkdir(parents=True, exist_ok=False)
    for mode in MODES:
        (output / mode).mkdir()
    images = {k: render_case(data / r["image_path"], r, scenes[r["scene_id"]], font, output)
              for k, r in cases.items()}
    check(len({v[m] for v in images.values() for m in (*MODES, "original")}) == 120, "duplicate image")
    receipt = dict(pillow=PIL.__version__, font_sha256=sha256(font), images=images)
    path = output / "labels.json"
    path.write_bytes((json.dumps(receipt, separators=(",", ":")) + "\n").encode())
    print("Verified 24 original charts and 96 selective label images:", sha256(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "font", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    build(args.data, args.font, args.output)
