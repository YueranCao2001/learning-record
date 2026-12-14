"""Verify changed pixels and chart geometry against the archived point-panel inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import PIL
from PIL import Image, ImageChops, ImageColor, ImageDraw


ARCHIVE = Path(__file__).resolve().parent / "results/2026-12-14/v3-points/data"
EDGES = (("00", "01"), ("10", "11"), ("00", "10"), ("01", "11"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_chart(folder, scene, row):
    key = row["case_id"]
    path = folder / row["image_path"]
    require(sha(path) == row["image_sha256"], f"changed PNG: {key}")
    layout = scene["layout"]
    with Image.open(path) as image:
        require(image.format == "PNG" and image.mode == "RGB" and list(image.size) == layout["size"], key)
        rgb = image.copy()
    left, top, right, bottom = layout["plot"]
    color = ImageColor.getrgb(scene["color"])
    points = []
    for i, value in enumerate(row["values"]):
        x = left + round((i + 0.5) * (right - left) / len(row["values"]))
        y = bottom - round(value * (bottom - top) / layout["top_tick"])
        points.append((x, y))
        if scene["chart_type"] == "bar":
            valid = (rgb.getpixel((x, y - 1)) != color
                     and all(rgb.getpixel((x, py)) == color for py in range(y, bottom)))
        else:
            # Marker interior is the line color, its radius-seven outline is not.
            valid = rgb.getpixel((x, y)) == color and all(
                rgb.getpixel((x + 5 * dx, y + 5 * dy)) == color
                and rgb.getpixel((x + 7 * dx, y + 7 * dy)) != color
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))
        require(valid, f"color or height mismatch: {key} point {i}")
    return rgb, points


def compare(scene, before, after, index):
    delta = ImageChops.difference(before[0], after[0])
    red, green, blue = delta.split()
    changed = ImageChops.lighter(red, ImageChops.lighter(green, blue))
    box = changed.getbbox()
    left, top, right, bottom = scene["layout"]["plot"]
    require(box and left + 2 <= box[0] and top <= box[1] and box[2] <= right and box[3] < bottom,
            f"no change or change outside plot: {box}")
    mask = Image.new("L", changed.size)
    draw = ImageDraw.Draw(mask)
    x, y0 = before[1][index]
    y1 = after[1][index][1]
    if scene["chart_type"] == "bar":
        draw.rectangle((x - 32, min(y0, y1), x + 32, max(y0, y1) - 1), fill=255)
    for _, points in (before, after):
        x, y = points[index]
        if scene["chart_type"] == "line":
            draw.line(points[max(0, index - 1):index + 2], fill=255, width=5)
            draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=255)
        if scene["layout"]["annotate"]:
            draw.rectangle((x - 22, y - 28, x + 22, y - 3), fill=255)
    outside = ImageChops.subtract(changed, mask).getbbox()
    require(not outside, f"unexpected pixels outside changed geometry: {outside}")
    return dict(bbox=box, changed_pixels=sum(changed.histogram()[1:]))


def check_panel(folder):
    receipt = ARCHIVE / "data-receipt.json"
    require(sha(folder / receipt.name) == sha(receipt), "wrong data receipt")
    plan = json.loads(receipt.read_bytes())
    for name, digest in plan["files_sha256"].items():
        require(sha(folder / name) == digest, f"wrong input: {name}")
        if name != "combined.jsonl":
            require(sha(ARCHIVE / name) == digest, f"archive mismatch: {name}")
    rows = [json.loads(line) for line in (ARCHIVE / "manifest.jsonl").read_bytes().splitlines()]
    edges = []
    for scene in plan["scenes"]:
        key = scene["scene_id"]
        panel = {r["variant"]: r for r in rows if r["scene_id"] == key}
        charts = {v: load_chart(folder, scene, row) for v, row in panel.items()}
        high, low, distractor = scene["indices"]
        target = high if scene["target_role"] == "high" else low
        for a, b in EDGES:
            index = target if a[0] != b[0] else distractor
            pairs = zip(panel[a]["values"], panel[b]["values"], strict=True)
            require([i for i, (u, v) in enumerate(pairs) if u != v] == [index], f"{key}: {a}/{b}")
            edges.append(dict(scene_id=key, before=a, after=b, changed_index=index,
                              **compare(scene, charts[a], charts[b], index)))
    return dict(receipt_sha256=sha(receipt), script_sha256=sha(Path(__file__)), pillow=PIL.__version__,
                charts=len(rows), checked_positions=sum(len(r["values"]) for r in rows),
                edges_checked=len(edges), outside_mask_pixels=0,
                scope="RGB geometry and localization only. Does not verify text by OCR.",
                edges=edges)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = check_panel(args.data)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(args.output, sha(args.output))


if __name__ == "__main__":
    main()
