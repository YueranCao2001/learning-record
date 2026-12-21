"""v41. Compare frozen adapters under matched high/low point interventions.

The expansion decision is about new training data only. No result here modifies
the v40 veto, selects weights or opens a fresh release set.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import re

from score_dev import read_cases
from score_prompt_v10 import read_run
from transfer_layout_v19 import P, REFERENCE, REF_SHA, archive, check, encode, lines, load, sha

DEV = P / "results/2026-12-18/vision-v40/scores/dev.json"
DEV_SHA = "8e298092092a502add1dd062cf2bf24db35b67206d2753cf170e4a820e248f13"
MODELS = ("base", "parent", "vision")
VARIANTS = ("anchor", "high", "low")
ROLES = ("high", "low", "diff")


def group_cases(rows):
    """Join on scene, intervention and role. Never infer the role from file order."""
    groups = defaultdict(lambda: defaultdict(dict))
    for q in rows:
        scene, variant, role = q["scene"], q["variant"], q["role"]
        check(type(scene) is int and variant in VARIANTS and role in ROLES, "unknown scene or role")
        view = groups[scene][variant]
        check(role not in view, "duplicate role")
        check(q["task"] == ("difference" if role == "diff" else "read"), "unexpected task")
        check(q["answer_type"] == "integer" and type(q["expected"]) is int, "integer required")
        check(q["value_labels"] is False and q["chart_type"] in ("bar", "line"), "chart mismatch")
        step = q["tick_step"]
        check(type(step) is int and step in (10, 20, 30) and q.get("top_tick", 8*step) == 8*step,
              "axis mismatch")
        check(len(q["values"]) == 5 and all(type(n) is int and 0 <= n <= 8*step for n in q["values"]),
              "invalid values")
        view[role] = q
    check(len(groups) >= 2, "need at least two scenes")
    ids, hashes = set(), set()
    for versions in groups.values():
        check(set(versions) == set(VARIANTS), "missing variant")
        for view in versions.values():
            check(set(view) == set(ROLES), "incomplete triplet")
            h, l, d = (view[k] for k in ROLES)
            image, digest = h["image_id"], h["image_sha256"]
            check(image and image not in ids and re.fullmatch("[0-9a-f]{64}", digest)
                  and digest not in hashes, "duplicate or invalid image")
            ids.add(image)
            hashes.add(digest)
            for role, q in view.items():
                anchor = versions["anchor"][role]
                check(all(q[k] == h[k] for k in ("image_id", "image_sha256", "values", "unit")),
                      "triplet image mismatch")
                check(all(q[k] == anchor[k] for k in ("question", "unit", "chart_type", "tick_step")),
                      "intervention changes question or layout")
            hi, lo = h["expected"], l["expected"]
            check(hi > lo and hi-lo == d["expected"] and hi in h["values"] and lo in h["values"]
                  and d.get("operands", [hi, lo]) == [hi, lo], "bad operands")
        origin = versions["anchor"]
        deltas = []
        for role, fixed, sign in (("high", "low", 1), ("low", "high", -1)):
            moved = versions[role]
            changes = [(a, b) for a, b in zip(origin[role]["values"], moved[role]["values"]) if a != b]
            a, b = origin[role]["expected"], moved[role]["expected"]
            check(changes == [(a, b)] and (b-a)*sign > 0 and
                  moved[fixed]["expected"] == origin[fixed]["expected"], "wrong movement")
            deltas.append((b-a)*sign)
        check(deltas[0] == deltas[1], "unmatched gap change")
        check(all(type(q["delta"]) is int and q["delta"] == deltas[0]
                  for view in versions.values() for q in view.values()), "wrong declared delta")
    return groups


def triplet(view, model):
    """Direct and derived answers are separate. Missing values are never counted as stable."""
    attempts = [view[k]["outputs"][model] for k in ROLES]
    raw = [a["raw"]["status"] for a in attempts]
    answers = [a["formatted"] for a in attempts]
    def schema(status):
        return not status.startswith("invalid_")
    high, low, direct = (a["status"] == "correct" for a in answers)
    values = {r: a["observed"] if a["unit_correct"] else None for r, a in zip(ROLES, answers)}
    h, l, d = (values[r] for r in ROLES)
    difference = h-l if h is not None and l is not None else None
    derived = difference == view["diff"]["expected"]
    both = high and low
    return dict(values=values, high=high, low=low, reads=int(high)+int(low), both=both,
                direct=direct, all_three=both and direct, wrong_despite_both=both and not direct,
                direct_without_both=direct and not both, difference_of_reads=derived,
                cancelled=derived and not both, inconsistent=difference is not None and d is not None and d != difference,
                raw_schema=sum(map(schema, raw)), raw_correct=raw.count("correct"),
                formatted_schema=sum(schema(a["status"]) for a in answers),
                formatted_correct=sum(a["status"] == "correct" for a in answers),
                wrong_unit=sum(a["status"] == "wrong_unit" for a in answers))


def change(before, after, role):
    a, b = before["values"][role], after["values"][role]
    return b-a if a is not None and b is not None else None


def movement(before, after, role, delta):
    """The two direct gaps should both increase by delta. Low readings should decrease."""
    fixed = "low" if role == "high" else "high"
    sign = 1 if role == "high" else -1
    step = change(before, after, role)
    gap = change(before, after, "diff")
    stable = change(before, after, fixed) == 0
    return dict(fixed_stable=stable, fixed_correct=before[fixed] and after[fixed],
                moved_direction=step is not None and sign*step > 0,
                moved_exact=step == sign*delta, moved_correct=before[role] and after[role],
                gap_direction=gap is not None and gap > 0, gap_exact=gap == delta,
                gap_correct=before["direct"] and after["direct"],
                joint_response=stable and step == sign*delta and gap == delta)


def totals(records):
    result = {}
    for model in MODELS:
        rows = [q["models"][model] for q in records]
        result[model] = dict(n=len(rows), **{k: sum(r[k] for r in rows) for k in rows[0] if k != "values"})
        if "reads" in rows[0]:
            result[model].update(read_n=2*len(rows), question_n=3*len(rows))
    return result


def stratify(records, key):
    return {str(x): totals([q for q in records if q[key] == x]) for x in sorted({q[key] for q in records})}


def compare(images, key):
    gains, losses = [], []
    changes = defaultdict(int)
    for q in images:
        parent = q["models"]["parent"][key]
        vision = q["models"]["vision"][key]
        changes[q["scene"]] += int(vision)-int(parent)
        if parent != vision:
            (gains if vision else losses).append(q["image_id"])
    net = len(gains)-len(losses)
    leave = {str(k): net-v for k, v in sorted(changes.items())}
    return dict(gained=gains, lost=losses, delta=net, leave_one_out=leave,
                minimum=min(leave.values()), maximum=max(leave.values()))


def summarize(images, movements):
    paired = {k: compare(images, k) for k in ("high", "low", "both", "direct", "all_three")}
    return dict(overall=totals(images), by_step=stratify(images, "step"),
                by_chart=stratify(images, "chart"), by_variant=stratify(images, "variant"),
                movement=totals(movements), movement_by_role=stratify(movements, "variant"),
                movement_by_step=stratify(movements, "step"), movement_by_chart=stratify(movements, "chart"),
                paired=paired)


def evaluate(rows):
    groups = group_cases(rows)
    scenes, images, movements = [], [], []
    for i, versions in sorted(groups.items()):
        views = {}
        q = versions["anchor"]["high"]
        common = dict(scene=i, chart=q["chart_type"], step=q["tick_step"])
        for variant in VARIANTS:
            view = versions[variant]
            record = dict(**common, variant=variant, image_id=view["high"]["image_id"],
                          truth={r: view[r]["expected"] for r in ROLES},
                          models={m: triplet(view, m) for m in MODELS})
            images.append(record)
            views[variant] = record
        anchor = views["anchor"]
        delta = views["high"]["truth"]["diff"] - anchor["truth"]["diff"]
        moves = {}
        for variant in ("high", "low"):
            moves[variant] = {m: movement(anchor["models"][m], views[variant]["models"][m], variant, delta)
                              for m in MODELS}
            movements.append(dict(**common, variant=variant, models=moves[variant]))
        scenes.append(dict(**common, delta=delta, images=views, moves=moves))
    # Step 30 is descriptive only. It cannot promote or veto the original-scale study.
    primary_images = [q for q in images if q["step"] in (10, 20)]
    extra_images = [q for q in images if q["step"] == 30]
    check(len(primary_images) >= 6, "need at least two primary scenes")
    primary = summarize(primary_images, [q for q in movements if q["step"] in (10, 20)])
    extra = summarize(extra_images, [q for q in movements if q["step"] == 30]) if extra_images else None
    paired = primary["paired"]
    gate = dict(both_stable_gain=paired["both"]["minimum"] > 0,
                direct_stable_gain=paired["direct"]["minimum"] > 0,
                all_three_gain=paired["all_three"]["delta"] > 0)
    return dict(**summarize(images, movements), primary=primary, extra=extra,
                decision_scope="Primary step 10/20 only. Step 30 is descriptive.",
                checks=gate, recommend_expansion=all(gate.values()), scenes=scenes)


def score(root, replay):
    from build_adjacent_v41 import build
    build(root)  # Read-only verification of registered inputs, rows, audit and available pixels.
    manifest, audit = root/"data/manifest.jsonl", root/"data/audit.json"
    check(sha(manifest) == load(audit)["manifest"], "manifest changed")
    check(sha(REFERENCE) == REF_SHA and sha(DEV) == DEV_SHA, "reference changed")
    identity = load(DEV)["adapters"]
    adapters = dict(base=None, parent=identity["parent"], vision=identity["vision"])
    cases = read_cases(manifest)
    answers, layouts, runs = {}, {}, {}
    for model in MODELS:
        answers[model], layouts[model], runs[model] = read_run(
            root/model, cases, load(REFERENCE), adapters[model], manifest)
        check(layouts[model] == layouts["base"], "input length mismatch")
    rows = [dict(q, outputs={m: answers[m][key] for m in MODELS}) for key, q in cases.items()]
    report = evaluate(rows)
    report.update(scope="Training expansion diagnostic only. No transfer, weight selection or release.",
                  manifest=sha(manifest), audit=sha(audit), program=sha(Path(__file__)),
                  reference=REF_SHA, dev=DEV_SHA, adapters=adapters, runs=runs)
    archive(root/"scores", {"study.json": encode(report), "study.jsonl": lines(rows)}, replay)
    for model, section in report["primary"]["overall"].items():
        print("Primary", model, {k: section[k] for k in ("n", "reads", "both", "direct", "all_three")})
    print("Expand training", report["recommend_expansion"], report["checks"])
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    score(args.root, args.replay)
