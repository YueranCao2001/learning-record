"""Check the actual PNG positions and frozen processor inputs, independently of answers."""
import argparse
from hashlib import sha256
from pathlib import Path

from build_adjacent_v41 import PLOT, SIZE, build, inverse, y_at
from transfer_layout_v19 import P, archive, check, encode, load, read, sha

REFERENCE = P / "results/2026-12-18/vision-v40/diagnostic/vision/run-receipt.json"
CONFIGS = ("preprocessor_config.json", "processor_config.json")


def centers(q, rgb):
    """Measure five bar tops or circular marker centers in the rendered RGB array."""
    import numpy as np
    left, top, right, bottom = PLOT
    check(rgb.shape == (SIZE[1], SIZE[0], 3), "dimensions")
    xs = [left + round((i+0.5)*((right-left)/5)) for i in range(5)]
    color = bytes.fromhex(q["color"][1:])
    mask = (rgb == list(color)).all(axis=2)
    ys = []
    for x in xs:
        hit = np.flatnonzero(mask[:,x])
        check(len(hit) > 0, "empty mark")
        if q["chart_type"] == "bar":
            y = int(hit[0])
            check(hit[-1] == bottom-1 and len(hit) == bottom-y, "broken bar")
        else:
            # Inner disk spans y-6 .. y+6. The 1px outline hides the connecting line.
            check(len(hit) == 13 and hit[-1]-hit[0] == 12, "line center")
            y = int(hit[6])
        ys.append(y)
    decode = inverse(q["tick_step"])
    check([decode.get(y) for y in ys] == q["values"], "raster disagrees with manifest")
    return ys


def render_inputs(root, snapshot):
    import numpy as np
    import PIL
    import torch
    import torchvision
    import transformers
    from PIL import Image
    from transformers import AutoProcessor
    from run_baseline import SYSTEM_PROMPT, MODEL_REVISION

    ref = load(REFERENCE)
    check(snapshot.name == MODEL_REVISION == ref["revision"], "wrong snapshot")
    check(sha(P/"run_baseline.py") == ref["runner_sha256"], "runner drift")
    versions = dict(pillow=PIL.__version__, torch=torch.__version__,
                    torchvision=torchvision.__version__, transformers=transformers.__version__)
    check(all(ref["software"][k] == v for k,v in versions.items()), "processing software drift")
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    folder = root/"data"
    rows = read(folder/"manifest.jsonl")
    trace = []
    for q in rows[::3]:
        prompt = [{"role":"system", "content":[{"type":"text","text":SYSTEM_PROMPT}]},
                  {"role":"user", "content":[{"type":"image"}, {"type":"text","text":q["question"]}]}]
        text = processor.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True)
        with Image.open(folder/q["image_path"]) as raw:
            image = raw.convert("RGB")
            ys = centers(q,np.asarray(image))
            inputs = processor(text=[text],images=[image],return_tensors="pt")
        grid = inputs.image_grid_thw[0].tolist()
        pixels = inputs.pixel_values.to(torch.bfloat16).contiguous()
        check(grid == [1,30,48] and pixels.ndim == 2 and pixels.shape[0] == 1440, "grid drift")
        check(torch.isfinite(pixels).all().item(), "nonfinite pixels")
        if q["variant"] == "anchor":
            anchor = pixels.clone()
            anchor_ys = ys
        patches = (anchor != pixels).any(dim=1)
        trace.append(dict(image_id=q["image_id"],variant=q["variant"],scene=q["scene"],
                          centers=ys,delta_rows=[a-b for a,b in zip(anchor_ys,ys)],
                          changed_patch_rows=int(patches.sum()),
                          tensor_sha256=sha256(pixels.view(torch.uint8).numpy().tobytes()).hexdigest(),
                          grid=grid))
    return dict(environment=versions, revision=MODEL_REVISION,
                processor={k:sha(snapshot/k) for k in CONFIGS if (snapshot/k).is_file()}, trace=trace)


def verify(rows, trace):
    check(len(rows) == 216 and len(trace) == 72, "trace coverage")
    check(len({item["tensor_sha256"] for item in trace}) == 72, "identical processor inputs")
    for idx, (q, obs) in enumerate(zip(rows[::3],trace,strict=True)):
        check((q["image_id"],q["scene"],q["variant"]) == (obs["image_id"],obs["scene"],obs["variant"]),
              "case order changed")
        check(obs["grid"] == [1,30,48] and obs["centers"] == [y_at(v,q["tick_step"]) for v in q["values"]],
              "unverified coordinates")
        a = trace[idx - idx%3]
        moves = [y-z for y,z in zip(a["centers"],obs["centers"])]
        check(obs["delta_rows"] == moves, "shift mismatch")
        dy = [n for n in moves if n]
        if q["variant"] == "anchor":
            check(not dy and obs["changed_patch_rows"] == 0, "anchor changed")
        else:
            check(len(dy)==1 and (dy[0]>0)==(q["variant"]=="high"), "unintended movement")
            check(0 < obs["changed_patch_rows"] <= 1440, "no measurable change")
    changed = [q for q in trace if q["variant"] != "anchor"]
    distances = [max(map(abs,q["delta_rows"])) for q in changed]
    counts = [q["changed_patch_rows"] for q in changed]
    return dict(points=len(trace)*5, interventions=len(changed), displacement_px=[min(distances),max(distances)],
                one_pixel=distances.count(1), changed_rows_range=[min(counts),max(counts)])


def run(root, snapshot):
    build(root)
    directory = root/"scores"
    if snapshot:
        raw = render_inputs(root,snapshot)
    else:
        saved = load(directory/"pixels.json")
        raw = {k:saved[k] for k in ("environment","revision","processor","trace")}
    result = verify(read(root/"data/manifest.jsonl"),raw["trace"])
    obj = dict(program=sha(Path(__file__)), manifest=sha(root/"data/manifest.jsonl"),
               scope="CPU image processor, one representative prompt per chart. BF16 input differences only. "
                     "Replay checks trace and summary; regeneration needs PNGs and original model snapshot.",
               summary=result, **raw)
    archive(directory, {"pixels.json":encode(obj)}, snapshot is None)
    print(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--snapshot",type=Path)
    mode.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    run(args.root,args.snapshot)
