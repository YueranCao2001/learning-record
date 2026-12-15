"""Generate matched blank and axes-only controls from the frozen 32-chart development panel."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

from run_prefix_dev import POINTS, PROJECT, check, check_hash, read_cases, sha256


RECEIPT = "f88676abd48dc5cc16b331de912bfe5d6c8d21523f38392d9bb6c6d6bf266085"


def panel():
    receipt = POINTS / "data/data-receipt.json"
    check_hash(receipt, RECEIPT)
    spec = json.loads(receipt.read_bytes())
    manifest = POINTS / "data/manifest.jsonl"
    check_hash(manifest, spec["files_sha256"]["manifest.jsonl"])
    cases = read_cases(manifest)
    scenes = {s["scene_id"]: s for s in spec["scenes"]}
    check(len(scenes) == 8 and len(cases) == 32 and all(c["split"] == "dev" for c in cases.values()),
          "expected the original development panel")
    for key in scenes:
        check({r["variant"] for r in cases.values() if r["scene_id"] == key} == {"00", "01", "10", "11"},
              "incomplete scene")
    return spec, scenes, cases


def controls(source, layout, font):
    """Render only static elements. Neither control takes an array of data values."""
    from PIL import Image, ImageDraw
    from build_release_data import TEXT, get_font

    blank = Image.new("RGB", tuple(layout.size), layout.background)
    axes = blank.copy()
    draw = ImageDraw.Draw(axes)
    left, top, right, bottom = layout.plot
    x = left if layout.left_title else layout.size[0] // 2
    draw.text((x, 45), source.title, font=get_font(font, 32), fill=TEXT, anchor="lm" if layout.left_title else "mm")
    draw.text((left, top - 32), f"单位：{source.unit}", font=get_font(font, 20), fill=TEXT, anchor="lm")
    scale = (bottom - top) / layout.top_tick
    for tick in range(0, layout.top_tick + 1, layout.step):
        y = bottom - round(tick * scale)
        draw.line((left, y, right, y), fill="#C3CCD1", width=1)
        draw.text((left - 12, y), str(tick), font=get_font(font, 17), fill=TEXT, anchor="rm")
    draw.line((left, top, left, bottom, right, bottom), fill="#60717E", width=2)
    step = (right - left) / len(source.labels)
    for i, label in enumerate(source.labels):
        draw.text((left + round((i + 0.5) * step), bottom + 27), label,
                  font=get_font(font, 21), fill=TEXT, anchor="mm")
    return blank, axes


def audit(blank, axes, original, layout):
    """The original's leftmost clear plot column spans all major ticks, with no data marks."""
    from PIL import Image, ImageChops, ImageColor

    check(all(im.mode == "RGB" and im.size == tuple(layout.size) for im in (blank, axes, original)),
          "canvas mismatch")
    bg = ImageColor.getrgb(layout.background)
    check(blank.getcolors(1) == [(blank.width * blank.height, bg)], "nonblank background")
    left, top, right, bottom = layout.plot
    # Keep both axis strokes, all margins, title, unit, and tick/category text byte-for-byte.
    interior = (left + 2, top, right + 1, bottom)
    column = original.crop((left + 2, top, left + 3, bottom))
    expected = original.copy()
    expected.paste(column.resize((right - left - 1, bottom - top), Image.Resampling.NEAREST), interior)
    check(ImageChops.difference(expected, axes).getbbox() is None, "unexpected marks or changed fixed regions")
    check(ImageChops.difference(axes, original).getbbox() is not None, "source has no data")


def build(output, font):
    import PIL
    from PIL import Image
    from build_release_data import Layout, Source, render

    spec, scenes, cases = panel()
    check_hash(font, spec["font_sha256"])
    check_hash(PROJECT / "build_release_data.py", spec["sources_sha256"]["build_release_data.py"])
    check(PIL.__version__ == spec["pillow"], "unexpected rendering version")
    output.mkdir(parents=True, exist_ok=False)
    for mode in ("blank", "axes"):
        (output / mode).mkdir()
    records = {}
    for sid, scene in scenes.items():
        source, layout = Source(**scene["source"]), Layout(**scene["layout"])
        blank, axes = controls(source, layout, font)
        for row in cases.values():
            if row["scene_id"] != sid:
                continue
            buffer = BytesIO()
            render(buffer, row["chart_type"], source, layout, row["values"], row["color"], font)
            check(hashlib.sha256(buffer.getvalue()).hexdigest() == row["image_sha256"], "original image drift")
            with Image.open(buffer) as original:
                audit(blank, axes, original, layout)
        records[sid] = {}
        for mode, im in (("blank", blank), ("axes", axes)):
            path = output / mode / f"{sid}.png"
            im.save(path, format="PNG")
            records[sid][mode] = sha256(path)
    check(len({r["blank"] for r in records.values()}) == 1 and len({r["axes"] for r in records.values()}) == 8,
          "expected one blank canvas and eight static charts")
    data = dict(source_sha256=RECEIPT, builder_sha256=sha256(Path(__file__)), pillow=PIL.__version__,
                font_sha256=spec["font_sha256"], originals_verified=len(cases), scenes=records)
    (output / "images.json").write_bytes((json.dumps(data, indent=2) + "\n").encode())
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True)
    args = parser.parse_args()
    build(args.output, args.font)
    print("Verified 32 originals and 16 control files.", sha256(args.output / "images.json"))
