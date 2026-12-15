"""Reproducible full-frame and plot-only image inputs at the same visual budget."""

import argparse
import json
from pathlib import Path

from build_unit_shift import lines
from run_encoder_shift import PROJECT, ROOT, check, check_hash, load_json, records, sha256
from train_unit_shift import prepare

MODES = ("full", "crop")
CANVAS = (1600, 1024)
BOX = (48, 76, 784, 492)
INSIDE = (1600, 904)
PAD = (CANVAS[1] - INSIDE[1]) // 2
ORIGINAL = ROOT / "micro/base"
PROTOCOL = PROJECT / "scale-protocol.json"


def rebuilt(hashes):
    outputs = {}
    for k, row in prepare()[2]["micro"].items():
        key = k if row["task"] == "difference" else k.rsplit("-", 1)[0]
        outputs[k] = dict(row, image_sha256=hashes[key])
    return outputs


def manifests(rows):
    out = {name: lines(r for r in rows.values() if r["task"] == task)
           for name, task in (("manifest.jsonl", "difference"), ("probes.jsonl", "read"))}
    out["combined.jsonl"] = b"".join(out.values())
    return out


def build(data, root):
    import PIL
    from PIL import Image, ImageChops

    check(PIL.__version__ == "13.0.0", "wrong Pillow")
    root.mkdir(parents=True, exist_ok=False)
    receipt = dict(script=sha256(Path(__file__)), pillow=PIL.__version__, modes={})
    for mode in MODES:
        dest = root / mode
        (dest / "images").mkdir(parents=True)
        hashes = {}
        for k, case in records()["micro"].items():
            path = data / case["image_path"]
            check_hash(path, case["image_sha256"])
            with Image.open(path) as rgb:
                check(rgb.size == (812, 524) and rgb.mode == "RGB", k)
                bg = rgb.getpixel((0, 0))
                if mode == "full":
                    result = rgb.resize(CANVAS, Image.Resampling.BICUBIC)
                else:
                    # Everything below the title must survive the fixed crop.
                    restored = Image.new("RGB", rgb.size, bg)
                    restored.paste(rgb.crop(BOX), BOX[:2])
                    lost = ImageChops.difference(rgb, restored).getbbox()
                    check(lost and lost[3] < BOX[1], f"non-title content clipped: {k}")
                    result = Image.new("RGB", CANVAS, bg)
                    result.paste(rgb.crop(BOX).resize(INSIDE, Image.Resampling.BICUBIC), (0, PAD))
                result.save(dest / case["image_path"], format="PNG")
            hashes[k] = sha256(dest / case["image_path"])
        check(len(set(hashes.values())) == 48, "duplicate transformed inputs")
        files = {}
        for filename, blob in manifests(rebuilt(hashes)).items():
            (dest / filename).write_bytes(blob)
            files[filename] = sha256(dest / filename)
        receipt["modes"][mode] = dict(hashes=hashes, files=files)
    (root / "scale.json").write_bytes((json.dumps(receipt, indent=1) + "\n").encode())
    print(sha256(root / "scale.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    build(args.data, args.output)
