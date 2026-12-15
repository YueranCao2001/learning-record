"""Render three matched versions of the point-development charts and audit pixel changes."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform

import PIL
from PIL import Image, ImageChops, ImageColor, ImageDraw

from build_release_data import Layout, Source, TEXT, get_font, render
from run_prefix_dev import POINTS, PROJECT, check, check_hash, references, sha256


RECEIPT = "f88676abd48dc5cc16b331de912bfe5d6c8d21523f38392d9bb6c6d6bf266085"


def different_pixels(a, b):
    delta = ImageChops.difference(a, b)
    box = delta.getbbox()
    check(box is not None, "identical treatments")
    x0, y0, x1, y1 = box
    return [(x, y) for y in range(y0, y1) for x in range(x0, x1) if delta.getpixel((x, y)) != (0, 0, 0)]


def audit(images, layout, row, font):
    a, b, c = images
    check(all(im.size == tuple(layout.size) and im.mode == "RGB" for im in images), "canvas changed")
    left, top, right, bottom = layout.plot
    scale = (bottom - top) / layout.top_tick
    mid = {bottom - round(t * scale): t for t in range(layout.step // 2, layout.top_tick, layout.step)}
    check(len(mid) == 8, "wrong number of intervals")
    line = different_pixels(a, b)
    check({y for x, y in line} == set(mid), "grid changed outside midpoint rows")
    for x, y in line:
        check(left < x <= right and a.getpixel((x, y)) == ImageColor.getrgb(layout.background)
              and b.getpixel((x, y)) == ImageColor.getrgb("#C3CCD1"), "overwrote data or changed a margin")
    # Independent text-only rendering. It must reproduce the entire numbered chart from the grid.
    expected = b.copy()
    draw = ImageDraw.Draw(expected)
    for y, value in mid.items():
        draw.text((left - 12, y), str(value), font=get_font(font, 17), fill=TEXT, anchor="rm")
    check(ImageChops.difference(expected, c).getbbox() is None, "unexpected text delta")
    digits = different_pixels(b, c)
    check(all(x < left and min(abs(y - line_y) for line_y in mid) <= 10 for x, y in digits)
          and all(any(abs(y - line_y) <= 8 for x, y in digits) for line_y in mid), "missing tick labels")
    points = []
    for i, value in enumerate(row["values"]):
        x = left + round((i + 0.5) * ((right - left) / len(row["values"])))
        y = bottom - round(value * scale)
        check(all(im.getpixel((x, y)) == ImageColor.getrgb(row["color"]) for im in images),
              "point or bar top moved")
        points.append([x, y])
    return dict(points_xy=points, extra_y=sorted(mid), grid_pixels=len(line), tick_pixels=len(digits))


def build(output, font):
    cases, _, _ = references()
    source = POINTS / "data/data-receipt.json"
    check_hash(source, RECEIPT)
    prior = json.loads(source.read_bytes())
    check_hash(font, prior["font_sha256"])
    check(PIL.__version__ == prior["pillow"], "use the original rendering version")
    for name, digest in prior["sources_sha256"].items():
        check_hash(PROJECT / name, digest)
    scenes = {s["scene_id"]: s for s in prior["scenes"]}
    output.mkdir(parents=True, exist_ok=False)
    for mode in ("original", "grid", "ticks"):
        (output / mode / "images").mkdir(parents=True)
    records = []
    for k, r in cases.items():
        scene = scenes[r["scene_id"]]
        source = Source(**scene["source"])
        layout = Layout(**scene["layout"])
        paths = [output / mode / r["image_path"] for mode in ("original", "grid", "ticks")]
        for p, spec in ((paths[0], layout), (paths[2], replace(layout, step=layout.step // 2))):
            render(p, r["chart_type"], source, spec, r["values"], r["color"], font)
        check_hash(paths[0], r["image_sha256"])
        with Image.open(paths[0]) as a, Image.open(paths[2]) as dense:
            # Reject blended edges near the antialiased stroke of value labels.
            # Only a pure background-to-grid transition is allowed inside the plot.
            b = a.copy()
            background = ImageColor.getrgb(layout.background)
            line = ImageColor.getrgb("#C3CCD1")
            left, top, right, bottom = layout.plot
            for tick in range(layout.step // 2, layout.top_tick, layout.step):
                y = bottom - round(tick * ((bottom - top) / layout.top_tick))
                for x in range(left + 1, right + 1):
                    if a.getpixel((x, y)) == background and dense.getpixel((x, y)) == line:
                        b.putpixel((x, y), line)
            c = b.copy()
            c.paste(dense.crop((0, 0, left, a.height)), (0, 0))
            stats = audit((a, b, c), layout, r, font)
            b.save(paths[1], format="PNG")
        c.save(paths[2], format="PNG")
        digests = {mode: sha256(p) for mode, p in zip(("original", "grid", "ticks"), paths, strict=True)}
        records.append(dict(case_id=k, sha256=digests, **stats))
    check(len({h for r in records for h in r["sha256"].values()}) == 96, "duplicate chart")
    data = dict(source_sha256=RECEIPT, python=platform.python_version(), pillow=PIL.__version__,
                font_sha256=prior["font_sha256"], builder_sha256=sha256(Path(__file__)), images=records)
    (output / "images.json").write_bytes((json.dumps(data, separators=(",", ":")) + "\n").encode())
    print("Verified 32 chart triples", sha256(output / "images.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--font", required=True, type=Path)
    args = parser.parse_args()
    build(args.output, args.font)
