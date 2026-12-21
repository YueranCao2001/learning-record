"""v42 matched evidence diagnostic. No candidate selection or change to v40's veto."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from score_adjacent_v41 import DEV, DEV_SHA, ROLES, triplet
from score_dev import read_cases
from score_prompt_v10 import read_run
from transfer_layout_v19 import REFERENCE, REF_SHA, archive, check, encode, lines, load, sha

VARIANTS = ("plain", "marked", "typed")
BANDS = ("small", "large")


def matched_scenes(rows):
    groups = defaultdict(lambda: defaultdict(dict))
    for q in rows:
        i, variant, role = q["scene"], q["variant"], q["role"]
        check(type(i) is int and q["band"] == ("small" if i <= 8 else "large"), "band mismatch")
        check(variant in VARIANTS and role in ROLES and role not in groups[i][variant], "unexpected role")
        check(q["task"] == ("difference" if role == "diff" else "read"), "task mismatch")
        check(q["value_labels"] is (variant == "marked"), "unexpected annotation")
        groups[i][variant][role] = q
    check(set(groups) == set(range(1, 17)), "scene coverage")
    scenes = []
    for i, views in sorted(groups.items()):
        check(set(views) == set(VARIANTS) and all(set(g) == set(ROLES) for g in views.values()),
              "incomplete scene")
        source = views["plain"]["diff"]
        truth = {k: views["plain"][k]["expected"] for k in ROLES}
        check(truth["diff"] == truth["high"] - truth["low"] == i, "bad gap")
        for variant, view in views.items():
            for role, q in view.items():
                check(all(q[key] == source[key] for key in ("unit", "values", "chart_type", "tick_step"))
                      and q["expected"] == truth[role], "unmatched question")
                check(q["image_sha256"] == view["diff"]["image_sha256"] and
                      (q["image_sha256"] == source["image_sha256"]) == (variant != "marked"),
                      "evidence image mismatch")
                plain = views["plain"][role]["question"]
                check(q["question"].endswith(plain) and (q["question"] != plain) == (variant == "typed"),
                      "prompt mismatch")
        scores = {}
        for variant in VARIANTS:
            item = triplet(views[variant], "parent")
            value = item["values"]["diff"]
            error = None if value is None else value - truth["diff"]
            item.update(error=error, over=error is not None and error > 0,
                        under=error is not None and error < 0, unusable=error is None)
            scores[variant] = item
        scenes.append(dict(scene=i, band=source["band"], chart=source["chart_type"], step=source["tick_step"],
                           truth=truth, variants=scores))
    return scenes


def summarize(scenes, variant):
    items = [s["variants"][variant] for s in scenes]
    counts = {k: sum(r[k] for r in items) for k in items[0] if k not in ("values", "error")}
    check(sum(counts[k] for k in ("under", "direct", "over", "unusable")) == len(items),
          "bias partition mismatch")
    errors = [r["error"] for r in items if r["error"] is not None]
    n = len(errors)
    return dict(n=len(items), read_n=2*len(items), question_n=3*len(items), **counts,
                usable=n, bias=sum(errors)/n if n else None, mae=sum(map(abs, errors))/n if n else None,
                signed_error=dict(sorted(Counter(errors).items())),
                over_despite_both=sum(r["both"] and r["over"] for r in items))


def compare(scenes, variant, metric):
    """For over, a negative delta means fewer overestimates. Keep identities for both directions."""
    shifts = {}
    for s in scenes:
        v = s["variants"]
        shifts[s["scene"]] = int(v[variant][metric]) - int(v["plain"][metric])
    net = sum(shifts.values())
    leave = {str(i): net-change for i, change in shifts.items()}
    return dict(gained=[i for i, d in shifts.items() if d == 1], lost=[i for i, d in shifts.items() if d == -1],
                delta=net, leave_one_out=leave, minimum=min(leave.values()), maximum=max(leave.values()))


def evaluate(rows):
    scenes = matched_scenes(rows)
    bands = {k: [s for s in scenes if s["band"] == k] for k in BANDS}
    overall = {v: summarize(scenes, v) for v in VARIANTS}
    groups = {k: {v: summarize(group, v) for v in VARIANTS} for k, group in bands.items()}
    paired, checks = {}, {}
    for variant in VARIANTS[1:]:
        paired[variant] = {k: {key: compare(group, variant, key)
                               for key in ("both", "direct", "all_three", "over")}
                           for k, group in bands.items()}
        small, large = paired[variant]["small"], paired[variant]["large"]
        checks[variant] = dict(small_direct_gain=small["direct"]["minimum"] > 0,
                               small_over_reduction=small["over"]["maximum"] < 0,
                               large_direct_protected=large["direct"]["delta"] >= 0)
    return dict(overall=overall, by_band=groups, paired=paired, checks=checks,
                stable_improvement={v: all(result.values()) for v, result in checks.items()}, scenes=scenes)


def score(root, replay):
    from build_evidence_v42 import build
    build(root)
    manifest, audit = root/"data/manifest.jsonl", root/"data/audit.json"
    check(sha(manifest) == load(audit)["manifest"], "manifest changed")
    check(sha(REFERENCE) == REF_SHA and sha(DEV) == DEV_SHA, "reference changed")
    cases = read_cases(manifest)
    adapter = load(DEV)["adapters"]["parent"]
    answers, _, run = read_run(root/"parent", cases, load(REFERENCE), adapter, manifest)
    rows = [dict(q, outputs={"parent": answers[key]}) for key, q in cases.items()]
    report = evaluate(rows)
    report.update(scope="Input evidence diagnostic on v35 only. No adapter selection, transfer or release.",
                  manifest=sha(manifest), audit=sha(audit), program=sha(Path(__file__)), reference=REF_SHA,
                  dev=DEV_SHA, adapter=adapter, run=run)
    archive(root/"scores", {"study.json": encode(report), "study.jsonl": lines(rows)}, replay)
    for band, group in report["by_band"].items():
        for variant, summary in group.items():
            print(band, variant, {k: summary[k] for k in ("n", "both", "direct", "over", "under", "unusable")})
    print("Stable improvement", report["stable_improvement"])
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    score(args.root, args.replay)
