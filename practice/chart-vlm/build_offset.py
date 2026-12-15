"""Matched training charts: translate the two queried values together within a scene."""
import argparse
from collections import Counter
from hashlib import sha256 as digest
from io import BytesIO
import json
from pathlib import Path

from build_unit_shift import DATA, PROJECT, ROOT, check, check_hash, check_probes, lines, load_json, position, read_cases, source
from train_unit_shift import prepare, sha256

# A fixed design, chosen on training geometry and value counts only. A scene's
# four variants all use the same translation. Annotated charts are byte-identical.
SHIFTS = {2: 4, 3: -2, 4: -4, 5: 1, 7: -2, 8: 2, 9: -2, 10: -3, 12: -1, 13: 4, 14: -2, 15: 1}
OUT = ROOT.parent / "offset"


def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=1) + "\n").encode()


def describe(rows):
    probes = [r for r in rows.values() if r["task"] == "read" and not r["value_labels"]]
    # Never use the scene's target-position field as a proxy for the other operand.
    def counts(fn):
        return {str(k): n for k, n in sorted(Counter(fn(r) for r in probes).items())}
    return dict(n=len(probes), last=counts(lambda r: r["expected"] % 10),
                around_five=counts(lambda r: (r["expected"] + 2) % 5 - 2),
                position=counts(lambda r: position(r["expected"], r["tick_step"])),
                by_step={str(step): dict(sorted(Counter(str(r["expected"] % 10) for r in probes
                                                        if r["tick_step"] == step).items())) for step in (10, 20)},
                next_to_tick=counts(lambda r: {-1: -1, 1: 1}.get(
                    (r["expected"] + r["tick_step"] // 2) % r["tick_step"] - r["tick_step"] // 2, 0)))


def disjoint(rows, dev):
    for field in ("source_group", "template_family", "image_sha256", "question", "values", "operands"):
        def signatures(records):
            return {tuple(row[field]) if isinstance(row[field], list) else row[field]
                    for row in records if field in row}
        left, right = signatures(rows), signatures(dev)
        check(left and right and not left.intersection(right), "data overlap: " + field)


def translate(row, delta):
    values = row["values"].copy()
    for label in row["operand_labels"]:
        values[row["labels"].index(label)] += delta
    operands = [values[row["labels"].index(label)] for label in row["operand_labels"]]
    check(len(set(values)) == 5 and min(values) > 0, "overlapping or invalid values")
    check([a + delta for a in row["operands"]] == operands and
          operands[0] - operands[1] == row["expected"], "changed difference")
    check([len(str(x)) for x in operands] == [len(str(x)) for x in row["operands"]], "digit count")
    return values, operands


def render_pair(row, scene, values, font, dest):
    from PIL import Image, ImageChops
    from build_release_data import Layout, Source, render

    layout = Layout(**scene["layout"])
    original = BytesIO()
    for stream, numbers in ((original, row["values"]), (dest, values)):
        render(stream, scene["chart_type"], Source(**scene["source"]), layout, numbers, scene["color"], font)
    check(digest(original.getvalue()).hexdigest() == row["image_sha256"], "old image drift")
    with Image.open(original) as a, Image.open(dest) as b:
        box = ImageChops.difference(a, b).getbbox()
        if row["value_labels"]:
            check(box is None, "annotated image changed")
        else:
            x, y, right, bottom = layout.plot
            check(box and x <= box[0] < box[2] <= right + 1 and y <= box[1] < box[3] <= bottom + 1,
                  "changes outside the plotting area")
    return dict(sha256=sha256(dest), bbox=list(box) if box else None)


def build(output=None, font=None, saved=None):
    ref, pf, previous, _ = prepare()
    old = previous["train"]
    spec = source("train")[0]
    spec_by_id = {s["scene_id"]: s for s in spec["scenes"]}
    check_hash(PROJECT / "build_release_data.py", spec["sources_sha256"]["build_release_data.py"])
    if output is not None:
        import PIL
        check(PIL.__version__ == spec["pillow"], "wrong Pillow version")
        check_hash(font, spec["font_sha256"])
        output.mkdir(parents=True, exist_ok=False)
        (output / "images").mkdir()
    cases, probes, images, crossed = {}, {}, {}, []
    for key, row in old.items():
        if row["task"] != "difference":
            continue
        sid = row["scene_id"]
        scene = spec_by_id[sid]
        amount = SHIFTS.get(int(sid[-2:]), 0)
        check((amount == 0) == row["value_labels"] == scene["layout"]["annotate"], "wrong treatment")
        values, ops = translate(row, amount)
        layout = scene["layout"]
        check(max(values) < layout["top_tick"] and row["tick_step"] == layout["step"], "tick bounds")
        step = row["tick_step"]
        if row["variant"] == "00" and any(a // step != b // step for a, b in zip(row["operands"], ops)):
            crossed.append(sid)
        if output is not None:
            item = render_pair(row, scene, values, font, output / row["image_path"])
        else:
            item = saved["images"][key]
        check((item["sha256"] == row["image_sha256"]) == (amount == 0), "wrong image treatment")
        images[key] = item
        target = int(row["target_role"] == "low")
        attr = dict(image_sha256=item["sha256"], position=position(ops[target], step))
        cases[key] = dict(row, **attr, values=values, operands=ops)
        for i, suffix in enumerate(("-high", "-low")):
            q = key + suffix
            check(old[q]["expected"] + amount == ops[i], "point identity")
            probes[q] = dict(old[q], **attr, expected=ops[i])
    check_probes(cases, probes)
    rows = cases | probes
    check(len(cases) == len({r["image_sha256"] for r in cases.values()}) == 64 and len(probes) == 128,
          "unexpected chart count")
    check(list(rows) == list(old) and all(rows[k] == old[k] for k in old if old[k]["value_labels"]),
          "case order or labelled control changed")
    dev = list(previous["micro"].values())
    for path in DATA.values():
        for f in ("manifest.jsonl", "probes.jsonl"):
            dev.extend(read_cases(path / f).values())
    for controls in (rows, old):
        disjoint(list(controls.values()), dev)
    files = {"manifest.jsonl": lines(cases.values()), "probes.jsonl": lines(probes.values()),
             "combined.jsonl": lines(rows.values())}
    meta = dict(builder=sha256(Path(__file__)), pillow=spec["pillow"], font_sha256=spec["font_sha256"],
                shifts={str(i): v for i, v in SHIFTS.items()}, crossed_anchor_scenes=crossed,
                before=describe(old), after=describe(rows), images=images,
                files={k: digest(v).hexdigest() for k, v in files.items()})
    check(meta["after"]["around_five"] == {"-2": 18, "-1": 28, "0": 4, "1": 28, "2": 18},
          "unexpected offsets")
    if output is not None:
        for name, blob in files.items():
            (output / name).write_bytes(blob)
        (output / "inputs.json").write_bytes(encode(meta))
    else:
        check(meta == saved, "training manifest changed")
    return ref, pf, rows, meta


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--font", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    info = build(args.output, args.font)[-1]
    print(info["after"], info["files"]["combined.jsonl"])
