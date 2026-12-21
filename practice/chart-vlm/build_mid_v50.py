"""Append 64 whole-interval examples with disjoint operands to the unchanged, frozen mask-v6 full training input."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import re
from shutil import copyfile

import build_pairs_v49 as pairs
from history_v41 import D, EXTRA, BUILDERS, historical_files, recover, vocabulary
from train_anchor_v4 import pool
from transfer_layout_v19 import P, archive, check, encode, lines, load, read, sha

SEED = 501221
ANCHOR = P.parents[2]/"tmp/chart-vlm-20261216/response-v4/anchor/data"
FULL = "1b1e7b3d9b961712bdf8b2cc93ec96995b664ccfe77bbc658dc1f9c7d89d6d44"
TRAIN49 = pairs.DAY/"pairs-v49/data/manifest.jsonl"
PIN49 = "73f53079b35e2a6bce0ab786b0953a64d7e6cfa2ad237fc1d10a2ddda1df72e1"


def original():
    data = pool()
    plan = load(P/"mask-plan-v6.json")["stages"]["full"]
    check(len(data) == plan["steps"] == 200 and
          sha256(lines(data)).hexdigest() == plan["manifest"] == FULL, "v6 training drift")
    return data


TRAIN3 = D/"2026-12-14/v3/data/train/manifest.jsonl"
PIN3 = "b23d861046a7d85f641ee10c6b9b281ae272bcaf33cacf1fbafd1880cad4c815"


def targets(rows):
    return {tuple(q["operands"]) for q in rows if q["task"] == "difference"}


def visible(rows):
    return {pair for q in rows for pair in combinations(sorted(q["values"], reverse=True), 2)}


def allowed(old):
    """Use training sources only and protect the unexposed midpoint pairs on both scales."""
    check(sha(TRAIN3) == PIN3 and sha(TRAIN49) == PIN49, "training history drift")
    sources = [pairs.DAY/k for k in ("gap-v43/data/manifest.jsonl", "dense-v44/data/manifest.jsonl")]
    recent = [q for path in [*sources, TRAIN49] for q in read(path)]
    train3 = read(TRAIN3)
    check(all(q["split"] == "train" for q in [*recent, *train3, *old]), "non-training source")
    # v41 is an exclusion list only. It cannot supply a target absent from training.
    protected = visible(recent) | visible(read(pairs.DAY/"adjacent-v41/data/manifest.jsonl"))
    return targets(old) | visible(recent) | (targets(train3) & protected)


EVALUATION = {
    "2026-12-14/v3/data/dev": "3ba138792b3c76a89e4623b321fb37bb1b994c00bcf633ae15a38224ac9e5039",
    "2026-12-14/v3/data/holdout": "cbbc291d7c66c7d5e49a8e2885396fd4ada9af9cca9cd7edd56b4134845392d7",
    "2026-12-16/fresh-v4/data/holdout": "871fd26ed8aa4fbc43601c0d29659733df796e0fd6c4ad5767f25fc4e2ee73bb",
    "2026-12-16/fresh-v5/data/holdout": "9b1b31cd70314505e994c2e31524bd304a071a57becf102baef39fc234b57cd0",
}


def exclusions():
    # Exclusion only. Do not inspect answer or prediction fields.
    blocked = set()
    for sub, digest in EVALUATION.items():
        path = D/sub/"manifest.jsonl"
        check(sha(path) == digest, "evaluation input drift")
        for row in read(path):
            if row["task"] == "difference":
                blocked.add(tuple(sorted(row["operands"], reverse=True)))
    check(len(blocked) == 39, "incomplete historical exclusions")
    return blocked


def design(series, eligible):
    """Exclude earlier five-value sets, using no score or evaluation answer."""
    rng = Random(SEED)
    prior = {tuple(sorted(vs)) for vs in series}
    blocked = exclusions()
    permitted = eligible - blocked
    used, rows = set(), []
    for step in (10, 20):
        for intervals in range(1, 5):
            lows = [lo for lo in range(step//2, (8-intervals)*step, step)
                    if (lo+intervals*step, lo) in permitted]
            if (step, intervals) == (20, 3):
                check(not lows, "unexpected midpoint availability")
                # No allowed midpoint pair here. Preserve the 60-unit gap and equal offsets.
                lows = [lo for lo in range(step//2, 8*step-step//2-intervals*step+1)
                        if lo % 5 and (lo+intervals*step, lo) in permitted]
            check(lows, "no protected midpoint operands")
            rng.shuffle(lows)
            for replica in range(8):
                lo = lows[replica % len(lows)]
                hi = lo + intervals*step
                # None of the three other points can be a midpoint on either scale.
                candidates = [v for v in range(step//2, 8*step-step//2+1)
                              if v % 5 and min(abs(v-hi), abs(v-lo)) >= 3]
                for _ in range(1000):
                    values = [hi, lo, *rng.sample(candidates, 3)]
                    key = tuple(sorted(values))
                    if blocked.intersection(combinations(reversed(key), 2)):
                        continue
                    if min(b-a for a,b in zip(key,key[1:])) >= 3 and key not in used and key not in prior:
                        break
                else:
                    raise ValueError("insufficient five-value sets")
                used.add(key)
                rng.shuffle(values)
                high, low = values.index(hi), values.index(lo)
                idx = (replica + intervals + step//10) % 4 + 4*(replica//4)
                title, unit, group = pairs.SOURCES[idx]
                labels = group.split()
                kind = ("bar", "line")[replica//4]
                prompt = ("读图计算，{}比{}多多少{}？", "请问图上{}与{}相差多少{}？")[replica % 2]
                key = f"mid-v50-{kind}-{step}-{intervals}-{replica%4}"
                rows.append(dict(split="train", case_id=key, image_id=key, scene=key, chart_type=kind,
                                 tick_step=step, top_tick=step*8, value_labels=False,
                                 position="midpoint_operands" if lo % step == step//2 else "equal_offset",
                                 source_group=f"pairs-source-{idx}", title=title, labels=labels,
                                 template_family=f"v3-train-{step}-axis", task="difference", values=values,
                                 color=pairs.COLORS[replica//2 % 2], indices=[high, low],
                                 operand_labels=[labels[high], labels[low]], operands=[hi, lo],
                                 question=prompt.format(labels[high], labels[low], unit),
                                 expected=intervals*step, unit=unit, answer_type="integer",
                                 image_path=f"images/{key}.png"))
    check(len(rows) == len(used) == 64 and not used & prior, "midpoint combination overlap")
    return rows


def overlap(rows, history):
    # This operation is descriptive only. It runs after the examples have been fixed.
    targets = [tuple(q["operands"]) for q in rows if q["task"] == "difference"]
    old = {tuple(sorted(q["operands"], reverse=True)) for q in history
           if isinstance(q.get("operands"), list) and len(q["operands"]) == 2}
    shown = {pair for q in history if "values" in q
             for pair in combinations(sorted(q["values"], reverse=True), 2)}
    images = {q["image_sha256"] for q in history}
    order = {tuple(q["values"]) for q in history if "values" in q}
    sets = {tuple(sorted(vs)) for vs in order}
    sources = {q.get("source_group") for q in history}
    return dict(rows=len(rows), distinct_targets=len(set(targets)),
                historical_explicit_target_overlap=len(old.intersection(targets)),
                historical_explicit_target_rows=sum(t in old for t in targets),
                historical_visible_overlap=len(shown.intersection(targets)),
                image_rows=sum(q["image_sha256"] in images for q in rows),
                series_rows=sum(tuple(q["values"]) in order for q in rows),
                unordered_series_rows=sum(tuple(sorted(q["values"])) in sets for q in rows),
                source_rows=sum(q["source_group"] in sources for q in rows))


def audit_overlap(new, old):
    paths = sorted(set(historical_files()) | {D/name for name in EXTRA})
    groups = {f:read(f) for f in paths}
    recover(groups, vocabulary([P/f"build_{name}.py" for name in BUILDERS])[1])
    history = [q for rows in groups.values() for q in rows]
    for f in [pairs.DAY/"adjacent-v41/data/manifest.jsonl",
              *(pairs.DAY/k for k in pairs.RECENT), TRAIN49]:
        history.extend(read(f))
    panels = [q for f, data in groups.items() for q in data
              if q.get("split") in ("dev", "holdout", "confirmation")
              or any(part in f.relative_to(D).as_posix() for part in ("/dev/", "holdout", "confirmation"))]
    frozen = [q for f, data in groups.items() for q in data if any(part in f.relative_to(D).as_posix()
              for part in ("v3/data/dev/", "v3/data/holdout/", "fresh-v4/data/holdout/", "fresh-v5/data/holdout/"))]
    check(frozen and panels, "missing historical panels")
    result = dict(new_vs_history=overlap(new, history), new_vs_evaluation=overlap(new, panels),
                  new_vs_v3_to_v5=overlap(new, frozen), old_vs_evaluation=overlap(old, panels),
                  old_vs_v3_to_v5=overlap(old, frozen))
    check(not result["new_vs_history"]["unordered_series_rows"] and not result["new_vs_history"]["image_rows"]
          and not result["new_vs_evaluation"]["source_rows"], "midpoint leakage")
    return result


def draw(folder, anchor, old, new, font):
    import PIL
    from build_release_data import Layout, Source, render
    check(load(pairs.PLAN)["render"] == dict(font=sha(font), pillow=PIL.__version__), "renderer drift")
    check(sha(anchor/"manifest.jsonl") == FULL, "anchor input changed")
    (folder/"images").mkdir(parents=True, exist_ok=False)
    for q in old:
        path = folder/q["image_path"]
        if not path.exists():
            copyfile(anchor/q["image_path"], path)
        check(sha(path) == q["image_sha256"], "anchor image changed")
    for q in new:
        src = Source(q["source_group"], q["title"], q["unit"], tuple(q["labels"]))
        layout = Layout(q["template_family"], pairs.SIZE, pairs.PLOT, q["tick_step"], q["top_tick"],
                        False, q["tick_step"] == 20, "#F9FBFF")
        render(folder/q["image_path"], q["chart_type"], src, layout, q["values"], q["color"], font)


def build(root, font=None, images=False, anchor=ANCHOR):
    old = original()
    check(sha(TRAIN49) == PIN49, "v49 drift")
    # v49 already verifies the eight training-only category sets against the historical vocabulary.
    _, _, series, _, history = pairs.prior()
    series.update(tuple(q["values"]) for q in read(TRAIN49))
    eligible = allowed(old)
    new = design(series, eligible)
    check(targets(new) <= eligible and not visible(new) & exclusions(), "invalid training pair")
    for scale in (10, 20):
        legal = set(combinations(range(8*scale-scale//2, 0, -scale), 2))
        check(not ((visible(new) & legal) - eligible), "consumed reserved midpoint pair")
    folder = root/"data"
    if font:
        check(not folder.exists(), "refuse to replace inputs")
        draw(folder, anchor, old, new, font)
        digests = {q["image_path"]:sha(folder/q["image_path"]) for q in new}
    else:
        digests = {q["image_path"]:q["image_sha256"] for q in read(folder/"manifest.jsonl")[200:]}
    new = [dict(q, image_sha256=digests[q["image_path"]]) for q in new]
    rows = old + new
    hashes = {q["image_sha256"] for q in rows}
    check(len(hashes) == len({q["image_path"] for q in rows}) == 232
          and len({q["case_id"] for q in rows}) == 264 and
          all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes), "unexpected image or case count")
    if images or (folder/"images").exists():
        check(all(sha(folder/q["image_path"]) == q["image_sha256"] for q in rows), "training image drift")
    payload = lines(rows)
    audit = dict(seed=SEED, scope="training only", program=sha(Path(__file__)), v6=FULL, v49=PIN49,
                 history_sha256=history["sources_sha256"], manifest=sha256(payload).hexdigest(),
                 questions=264, images=232, reused_questions=200, reused_images=168, midpoint_operand_images=56, equal_offset_images=8,
                 whole_interval_questions=64, v3_to_v5_excluded_pairs=len(exclusions()),
                 training_pair_coverage=len(targets(new)), new_midpoint_combinations=0,
                 distractors_off_midpoints=192, train3=PIN3,
                 tasks=dict(Counter(q["task"] for q in rows)),
                 numeric_overlap="Training pairs only. Exclude all v3 to v5 explicit operand pairs, including distractors.",
                 overlap=audit_overlap(new, old))
    archive(folder, {"manifest.jsonl":payload, "audit.json":encode(audit)}, font is None)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--anchor", type=Path, default=ANCHOR)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--font", type=Path)
    mode.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    print("Questions", len(build(args.root, args.font, anchor=args.anchor)))