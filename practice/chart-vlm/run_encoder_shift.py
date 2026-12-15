"""Locate one-unit edits in frozen Qwen3-VL outputs before language decoding."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from audit_unit_pixels import FREE, PLAN, PLAN_SHA256, digest, pairs, prompt_inputs
from build_unit_shift import PROJECT, ROOT, SPECS, lines
from score_unit_shift import PIXEL_HASH
from train_unit_shift import check, check_hash, load_json, prepare, sha256

PLAN_FILE = PROJECT / "encoder-protocol.json"
METRICS = ("l2", "normalized")
GRIDS = {"train": (16, 24), "micro": (16, 25)}


def records():
    check_hash(PLAN, PLAN_SHA256)
    check_hash(ROOT / "pixels.json", PIXEL_HASH)
    for file, value in load_json(PLAN_FILE)["files"].items():
        check_hash(PROJECT / file, value)
    return {s: {k: v for k, v in dataset.items() if v["task"] == "difference"}
            for s, dataset in prepare()[2].items()}


def contrasts(split, cases):
    if split == "micro":
        return list(pairs(cases))
    return [("widen", k, k[:-2] + "1" + k[-1]) for k in cases if k[-2] == "0"]


def geometry(split, cases):
    """Use pixel centers on the first picture, never the destination, to define the windows."""
    images = load_json(ROOT / "inputs.json")[split]["images"]
    layouts = {s["scene_id"].replace("point-dev-", "unit-dev-"): s["layout"]
               for s in load_json(SPECS[split][0])["scenes"]}
    rows, cols = GRIDS[split]
    for kind, a, b in contrasts(split, cases):
        left, right = cases[a], cases[b]
        layout = layouts[left["scene_id"]]
        width, height = layout["size"]
        lo, _, hi, _ = layout["plot"]
        xs = [lo + round((i + .5) * ((hi - lo) / 5)) for i in range(5)]
        ys = images[a]["y"]
        centers = [(int((y + .5) * rows / height), int((x + .5) * cols / width))
                   for x, y in zip(xs, ys, strict=True)]
        check(all(0 < i < rows-1 and 0 < j < cols-1 for i, j in centers), "clipped window")
        check(all(d[1] - c[1] >= 3 for c, d in zip(centers, centers[1:])), "overlapping windows")
        changed = [i for i in range(5) if left["values"][i] != right["values"][i]]
        check(len(changed) == 1, "not a single-point edit")
        idx = changed[0]
        expected = left["labels"].index(left["distractor_label"]) if kind == "distractor" else images[a]["target"]
        check(idx == expected, "wrong target")
        truth = right["values"][idx] - left["values"][idx]
        dy = images[b]["y"][idx] - ys[idx]
        check(truth * dy < 0 and (kind == "distractor" or abs(truth) == 1), "displacement mismatch")
        yield dict(ids=[a, b], kind=kind, labelled=left["value_labels"], moved=idx, centers=centers,
                   delta=truth, dy=dy, crossed=int((images[b]["y"][idx]+.5) * rows / height) != centers[idx][0])


def near(peak, center):
    return max(abs(a-b) for a, b in zip(peak, center, strict=True)) <= 1


def choose(train):
    counts = {m: sum(near(row[m]["peak"], row["centers"][row["moved"]]) for row in train)
              for m in METRICS}
    return max(METRICS, key=counts.get), counts


def stable(rows, metric):
    counts = Counter()
    for row in rows:
        if not row["labelled"] and row["kind"] != "distractor":
            counts[row["ids"][0][:-3]] += int(near(row[metric]["peak"], row["centers"][row["moved"]]))
    return len(counts) == 4 and min(counts.values()) >= 2 and sum(counts.values()) >= 12


def find_peak(distance):
    pos = int(distance.argmax())
    return list(divmod(pos, distance.shape[1]))


def window(array, center):
    i, j = center
    return array[i-1:i+2, j-1:j+2]


def measure(features, grid, side, blank, edge):
    """Compute global peaks independently of truth. Direction is a separate oracle-location probe."""
    import torch
    import torch.nn.functional as F

    a, b = features
    delta = b-a
    maps = (delta.norm(dim=-1), (F.normalize(b, dim=-1)-F.normalize(a, dim=-1)).norm(dim=-1))
    for name, distance in zip(METRICS, maps, strict=True):
        check(tuple(distance.shape) == grid and torch.isfinite(distance).all() and float(distance.max()) > 0,
              "no finite signal")
        edge[name] = dict(peak=find_peak(distance), maximum=float(distance.max()),
                          windows=[float(window(distance, c).max()) for c in edge["centers"]],
                          background=float(distance[blank].max()))
    edge["blank_cells"] = int(blank.sum())
    edge["deep_peaks"] = [find_peak((y-x).norm(dim=-1)) for x, y in zip(*side, strict=True)]
    region = window(delta, edge["centers"][edge["moved"]]).mean((0, 1))
    check(float(region.norm()) > 0, "no local feature difference")
    return F.normalize(region, dim=0)


def fingerprint(tensor):
    import torch
    return hashlib.sha256(tensor.view(-1).contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def run(args):
    import platform
    import PIL
    import torch
    import torchvision
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    data = records()
    ref = load_json(ROOT / "micro/base/run-receipt.json")
    snapshot = args.model_snapshot.resolve()
    check(snapshot.name == ref["revision"], "base revision")
    check_hash(snapshot / "model.safetensors", ref["weight_sha256"])
    for file, value in load_json(PLAN)["processor_files_sha256"].items():
        check_hash(snapshot / file, value)
    software = dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
                    transformers=transformers.__version__, pillow=PIL.__version__, torch_cuda=torch.version.cuda)
    check(software == ref["software"], "software mismatch")
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": "cuda:0"}).eval()
    vision = model.model.visual
    check(vision.spatial_merge_size == 2 and vision.config.patch_size == 16
          and list(vision.deepstack_visual_indexes) == [5, 11, 17], "unexpected vision layers")
    torch.set_num_threads(4)
    pixel_ref = load_json(ROOT / "pixels.json")["pixels"]
    args.output.mkdir(parents=True, exist_ok=False)
    header = dict(source=sha256(Path(__file__)), protocol=sha256(PLAN_FILE), revision=ref["revision"],
                  weights=ref["weight_sha256"], software=software, gpu=torch.cuda.get_device_name(),
                  features={}, files={}, repeat=args.reverse)
    with torch.inference_mode():
        for split, cases in data.items():
            hidden, side, blanks = {}, {}, {}
            grid = GRIDS[split]
            signatures = {}
            for key in (reversed(cases) if args.reverse else cases):
                case = cases[key]
                path = args.data / split / case["image_path"]
                check_hash(path, case["image_sha256"])
                batch = prompt_inputs(processor, case["question"], path, ref["generation"]["system_prompt"])
                pixels = batch.pixel_values
                if split == "micro":
                    check(digest(pixels) == pixel_ref[key], "prior pixel mismatch")
                check(batch.image_grid_thw.tolist() == [[1, 2*grid[0], 2*grid[1]]], "image grid")
                # Four consecutive processor rows per merged token. A corner tile is pure background.
                tiles = pixels.view(*grid, -1)
                blanks[key] = (tiles == tiles[0, 0]).all(-1)
                check(int(blanks[key].sum()) > 10, "background reference")
                final, deep = model.model.get_image_features(pixels.cuda(), batch.image_grid_thw.cuda())
                check(len(final) == 1 and len(deep) == 3 and
                      all(tuple(x.shape) == (grid[0]*grid[1], 2048) for x in [final[0], *deep]), key)
                features = [x.detach().contiguous().cpu() for x in [final[0], *deep]]
                signatures[key] = hashlib.sha256("".join(fingerprint(x) for x in features).encode()).hexdigest()
                arrays = [x.float().view(*grid, -1) for x in features]
                hidden[key], side[key] = arrays[0], arrays[1:]
            header["features"][split] = {k: signatures[k] for k in cases}
            edges = list(geometry(split, cases))
            directions = []
            for edge in edges:
                a, b = edge["ids"]
                vector = measure((hidden[a], hidden[b]), grid, (side[a], side[b]), blanks[a] & blanks[b], edge)
                if split == "train":
                    directions.append(vector * edge["delta"])
                elif edge["kind"] != "distractor":
                    edge["direction_score"] = float(torch.dot(vector, prototype))
            if split == "train":
                prototype = torch.nn.functional.normalize(torch.stack(directions).mean(0), dim=0)
                header["prototype"] = fingerprint(prototype)
                header["chosen"], header["train_hits"] = choose(edges)
                print("Fixed on training cases:", header["chosen"], header["train_hits"], flush=True)
            blob = lines(edges)
            path = args.output / (split + ".jsonl")
            path.write_bytes(blob)
            header["files"][path.name] = sha256(path)
            print(split, len(cases), len(edges), len(blob), flush=True)
    (args.output / "receipt.json").write_bytes((json.dumps(header, indent=1) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "model-snapshot", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    run(parser.parse_args())
