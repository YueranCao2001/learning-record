"""Compare spatial peaks across input sizes on the original 16x25 coordinate grid."""

import argparse
import hashlib
from pathlib import Path

from build_scale_shift import (BOX, CANVAS, INSIDE, MODES, ORIGINAL, PAD, PROJECT, PROTOCOL, ROOT,
                               check, check_hash, lines, load_json, rebuilt, records, sha256)
from run_encoder_shift import PLAN, PLAN_SHA256, find_peak, fingerprint, geometry, prompt_inputs
from score_unit_shift import encoded

HASH = "2ce3222b5405b151c7bbb6f151ad38d169e90ce9eb84b6a5e604ae846b618c4d"
SCALE = ROOT.parent / "scale"


def original_cell(mode, peak):
    """Project a peak's center to the source canvas. Never clip padding to valid cells."""
    row, col = peak
    check(mode in MODES and type(row) is int and type(col) is int and 0 <= row < 32 and 0 <= col < 50,
          "peak outside high-resolution grid")
    if mode == "full":
        return [row // 2, col // 2]
    y = (row + .5) * CANVAS[1] / 32 - PAD
    if not 0 <= y < INSIDE[1]:
        return None
    x = (col + .5) * CANVAS[0] / 50
    left, top, right, bottom = BOX
    source_x = left + (right-left) * x / INSIDE[0]
    source_y = top + (bottom-top) * y / INSIDE[1]
    return [int(source_y*16/524), int(source_x*25/812)]


def metadata():
    check_hash(PROTOCOL, HASH)
    for file, digest in load_json(PROTOCOL)["files"].items():
        check_hash(PROJECT / file, digest)
    receipt = load_json(SCALE / "scale.json")
    check(receipt["script"] == sha256(PROJECT / "build_scale_shift.py"), "renderer changed")
    return receipt["modes"]


def measure(args):
    import platform
    import PIL
    import torch
    import torchvision
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    panels = metadata()
    ref = load_json(ORIGINAL / "run-receipt.json")
    software = dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
                    transformers=transformers.__version__, pillow=PIL.__version__, torch_cuda=torch.version.cuda)
    check(software == ref["software"], "software mismatch")
    snapshot = args.model_snapshot.resolve()
    check(snapshot.name == ref["revision"], "model snapshot")
    check_hash(snapshot / "model.safetensors", ref["weight_sha256"])
    check_hash(PLAN, PLAN_SHA256)
    for file, digest in load_json(PLAN)["processor_files_sha256"].items():
        check_hash(snapshot / file, digest)
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": "cuda:0"}).eval()
    cases = records()["micro"]
    check(not args.output.exists(), "new output required")
    args.output.mkdir(parents=True)
    header = dict(script=sha256(Path(__file__)), protocol=HASH, weights=ref["weight_sha256"],
                  software=software, reverse=args.reverse, features={}, hashes={})
    for mode in MODES:
        rows = rebuilt(panels[mode]["hashes"])
        fingerprints, results = {}, {}
        scenes = sorted({v["scene_id"] for v in cases.values()}, reverse=args.reverse)
        for scene in scenes:
            tensors = {}
            keys = [k for k in cases if cases[k]["scene_id"] == scene]
            for k in (reversed(keys) if args.reverse else keys):
                row = rows[k]
                path = args.data / mode / row["image_path"]
                check_hash(path, row["image_sha256"])
                items = prompt_inputs(processor, row["question"], path, ref["generation"]["system_prompt"])
                check(items.image_grid_thw.tolist() == [[1, 64, 100]], "wrong scale")
                with torch.inference_mode():
                    final, deep = model.model.get_image_features(items.pixel_values.cuda(), items.image_grid_thw.cuda())
                values = [x.detach().contiguous().cpu() for x in (*deep, final[0])]
                check(len(values) == 4 and all(x.shape == (1600, 2048) for x in values), "wrong features")
                fingerprints[k] = hashlib.sha256("".join(fingerprint(x) for x in values).encode()).hexdigest()
                tensors[k] = [x.view(32, 50, -1).float() for x in values]
            for item in geometry("micro", cases):
                a, b = item["ids"]
                if a not in tensors:
                    continue
                distances = [(x-y).norm(dim=-1) for x, y in zip(tensors[a], tensors[b], strict=True)]
                check(all(torch.isfinite(d).all() and d.max() > 0 for d in distances), "invalid distance")
                results[a, b] = dict(ids=[a, b], peaks=[find_peak(d) for d in distances])
        header["features"][mode] = {k: fingerprints[k] for k in cases}
        path = args.output / (mode + ".jsonl")
        path.write_bytes(lines(results[tuple(edge["ids"])] for edge in geometry("micro", cases)))
        header["hashes"][mode] = sha256(path)
        print(mode, len(cases), len(results), flush=True)
    (args.output / "receipt.json").write_bytes(encoded(header))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "model-snapshot", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    measure(parser.parse_args())
