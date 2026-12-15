"""Post-hoc sensitivity check on the one changed value, never part of the fit gate."""
import argparse
import hashlib
from collections import Counter
from itertools import product
from pathlib import Path

from build_offset import OUT, PROJECT, check, check_hash, encode, lines, load_json, sha256
from build_unit_shift import source
from small_fit_metrics import observe
from train_offset import prepare_offset

SCENE = "train-point-09"
APRIL = (46, 47)
MAY = (38, 39, 40)
JUNE = tuple(c + d for c in (51, 69) for d in range(-2, 3))


def charts(dest=None, font=None, saved=None):
    spec = source("train")[0]
    scene = next(r for r in spec["scenes"] if r["scene_id"] == SCENE)
    rows = prepare_offset(OUT / "inputs.json")[3]
    base = rows[SCENE + "-00-low"]
    check_hash(PROJECT / "build_release_data.py", spec["sources_sha256"]["build_release_data.py"])
    check(scene["indices"] == [1, 2, 3] and base["read_label"] == scene["source"]["labels"][2],
          "wrong target")
    if dest is not None:
        import PIL
        from build_release_data import Layout, Source, render
        check(PIL.__version__ == spec["pillow"], "wrong Pillow version")
        check_hash(font, spec["font_sha256"])
        (dest / "images").mkdir(parents=True, exist_ok=False)
    cases, anchors, images = {}, {}, {}
    for a, m, j in product(APRIL, MAY, JUNE):
        k = f"rain-{a}-{m}-{j}"
        path = f"images/{k}.png"
        values = [22, a, m, j, 58]
        if dest is not None:
            render(dest / path, scene["chart_type"], Source(**scene["source"]), Layout(**scene["layout"]),
                   values, scene["color"], font)
            images[k] = sha256(dest / path)
        else:
            images[k] = saved["images"][k]
        cases[k] = dict(case_id=k, split="diagnostic", scene_id=SCENE, image_path=path,
                        image_sha256=images[k], question=base["question"], expected=m, unit=base["unit"],
                        values=values, answer_type="integer", task="read", read_label=base["read_label"])
        if m == 39 and j in (51, 69):
            old = f"{SCENE}-{int(a == 47)}{int(j == 69)}"
            check(values == rows[old]["values"] and images[k] == rows[old]["image_sha256"] and
                  base["question"] == rows[old + "-low"]["question"], "anchor drift")
            anchors[k] = old + "-low"
    old_images = {r["image_sha256"] for r in rows.values()}
    check(len(set(images.values())) == 60 and len(anchors) == 4 and
          {k for k, v in images.items() if v in old_images} == set(anchors), "unexpected duplicated image")
    manifest = lines(cases.values())
    meta = dict(anchors=anchors, images=images, manifest_sha256=hashlib.sha256(manifest).hexdigest(),
                font=spec["font_sha256"], pillow=spec["pillow"], script=sha256(Path(__file__)))
    if dest is not None:
        (dest / "manifest.jsonl").write_bytes(manifest)
        (dest.parent / "inputs.json").write_bytes(encode(meta))
    else:
        check(saved == meta, "changed rain panel")
    return cases, meta


def audit(root, read):
    path = root / "rain"
    cases, meta = charts(saved=load_json(path / "inputs.json"))
    arms = {}
    for arm in ("base", "e4"):
        ref = load_json(root / "run" / arm / "run-receipt.json")
        run = load_json(path / arm / "run-receipt.json")
        for field in ("model_id", "revision", "weight_sha256", "runner_sha256", "software", "generation",
                      "model_config", "adapter_sha256"):
            check(ref.get(field) == run.get(field), "rain run mismatch")
        check(run["manifest_sha256"] == meta["manifest_sha256"] and run["cases"] == len(cases), "panel hash")
        old = {r["case_id"]: r["output"] for r in read(root / "run" / arm / "predictions.jsonl")}
        rows = read(path / arm / "predictions.jsonl")
        check([r["case_id"] for r in rows] == list(cases), "rain order")
        texts = {r["case_id"]: r["output"] for r in rows}
        check(all(texts[k] == old[v] for k, v in meta["anchors"].items()), "rain anchor reply changed")
        arms[arm] = {k: observe(cases[k], v)["value"] for k, v in texts.items()}
    grid, summary = [], {}
    for a, j in product(APRIL, JUNE):
        keys = [f"rain-{a}-{m}-{j}" for m in MAY]
        grid.append(dict(april=a, june=j, may=list(MAY), **{
            arm: [pred[k] for k in keys] for arm, pred in arms.items()}))
    for arm, pred in arms.items():
        by_truth = {}
        for i, m in enumerate(MAY):
            values = [r[arm][i] for r in grid]
            by_truth[str(m)] = dict(correct=values.count(m), invalid=values.count(None),
                                    answers=dict(sorted(Counter(map(str, values)).items())))
        summary[arm] = dict(by_truth=by_truth, all_three=sum(r[arm] == list(MAY) for r in grid),
                            constant=sum(None not in r[arm] and len(set(r[arm])) == 1 for r in grid),
                            new_correct=sum(pred[k] == cases[k]["expected"] for k in cases if k not in meta["anchors"]))
    summary["new_changes"] = {k: [arms["base"][k], arms["e4"][k]] for k in cases if k not in meta["anchors"]
                              and arms["base"][k] != arms["e4"][k]}
    return dict(anchors=meta["anchors"], summary=summary, rows=grid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    charts(args.root / "rain/data", args.font)
