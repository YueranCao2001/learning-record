"""Post-veto v35 control. No change to candidate selection, transfer scores or release."""
import argparse
from collections import defaultdict
from pathlib import Path

from score_dev import read_cases
from score_prompt_v10 import read_run
from score_ticks_v38 import correct, observed
from transfer_layout_v19 import REFERENCE, REF_SHA
from transfer_vision_v40 import PLAN, MANIFEST, archive, check, encode, load, panel, read, score, sha

VETO = "a8c4bbe480b72a7c47796e07b6c8b1eefed05611c788deba53be1de0047ca358"


def difference_cases(rows, models, sweep=False):
    """Join independent questions by image and point, never by file position."""
    images = defaultdict(dict)
    for q in rows:
        group = images[q["image_id"]]
        check(q["role"] not in group, "duplicate image role")
        group[q["role"]] = q
    result = []
    for group in images.values():
        pairs = {"diff": ("inside", "tick")} if sweep else {s: tuple(s) for s in ("hl", "hm", "ml")}
        check(set(group) == set(pairs).union(*pairs.values()), "incomplete image")
        for role, (a, b) in pairs.items():
            q, x, y = group[role], group[a], group[b]
            check(q["image_sha256"] == x["image_sha256"] == y["image_sha256"], "image drift")
            if x["expected"] < y["expected"]:
                x, y = y, x
            check(x["expected"] - y["expected"] == q["expected"], "wrong operands")
            cases = {}
            for m in models:
                hi, lo = observed(x, m), observed(y, m)
                delta = None if hi is None or lo is None else hi - lo
                cases[m] = dict(readings=[hi, lo], both=correct(x, m) and correct(y, m),
                                difference_of_reads=delta, direct=observed(q, m), hit=correct(q, m))
            result.append(dict(id=q["case_id"], scene=q["scene"], labeled=q["value_labels"],
                               truth=[x["expected"], y["expected"]], expected=q["expected"], outputs=cases))
    return result


def conditional(cases, models):
    out = {}
    for m in models:
        both = [q for q in cases if q["outputs"][m]["both"]]
        missed = [q["id"] for q in both if not q["outputs"][m]["hit"]]
        out[m] = dict(total=len(cases), both=len(both), hit_if_both=len(both)-len(missed),
                      hit_other=sum(q["outputs"][m]["hit"] and not q["outputs"][m]["both"] for q in cases),
                      wrong_despite_reads=missed)
    return out


def compare(rows):
    check(rows, "empty comparison")
    count = {m: sum(correct(q, m) for q in rows) for m in ("base", "parent", "vision")}
    gained, lost, changed, offsets = [], [], [], defaultdict(int)
    for q in rows:
        a, b = correct(q, "parent"), correct(q, "vision")
        if a != b:
            (gained if b else lost).append(q["case_id"])
        if observed(q, "parent") != observed(q, "vision"):
            changed.append(q["case_id"])
        offsets[q["scene"]] += int(b) - int(a)
    gain = count["vision"] - count["parent"]
    check(gain == len(gained) - len(lost), "unbalanced changes")
    return dict(n=len(rows), correct=count, gained=gained, lost=lost, numeric_changes=changed,
                leave_one_scene_out=[gain-offsets[k] for k in sorted(offsets)])


def run(root, replay):
    check(sha(root/"scores/transfer.json") == VETO, "unexpected transfer result")
    frozen = panel(root)
    report = score(root, frozen, True)
    check(report["may_check_reload"] is False, "requires recorded veto")
    manifest = root/"transfer/data"/MANIFEST
    questions = read_cases(manifest)
    check(sha(REFERENCE) == REF_SHA, "inference recipe drift")
    answers, layout, runs = {}, {}, {}
    for m, folder, adapter in (("base", "transfer/base", None),
                               ("parent", "ablation/parent", load(PLAN)["parent"]),
                               ("vision", "transfer/vision", report["adapter"])):
        answers[m], layout[m], runs[m] = read_run(root/folder, questions, load(REFERENCE), adapter, manifest)
        check(layout[m] == layout["base"], "input length drift")
    records = [dict(q, outputs={m: answers[m][k] for m in answers}) for k, q in questions.items()]
    strata = {}
    for label in (False, True):
        for task in ("difference", "read"):
            subset = [q for q in records if q["value_labels"] == label and q["task"] == task]
            check(len(subset) == 48 and len({q["scene"] for q in subset}) == 16, "stratum mismatch")
            key = ("labels_" if label else "axis_") + task
            strata[key] = compare(subset)
            for step in (10, 20):
                strata[key+"_"+str(step)] = compare([q for q in subset if q["tick_step"] == step])
            print(key, strata[key]["correct"])
    transfer = difference_cases(records, answers)
    models = ("parent", "sequence", "vision")
    diagnostic = difference_cases(read(root/"scores/study.jsonl"), models, True)
    check(len(transfer) == 96 and len(diagnostic) == 48, "wrong case count")
    result = dict(scope="Post-veto diagnostic only. No replacement answers or candidate selection.",
                  veto=VETO, manifest=sha(manifest), runs=runs, program=sha(Path(__file__)),
                  strata=strata, diagnostic=conditional(diagnostic, models),
                  axis=conditional([q for q in transfer if not q["labeled"]], answers),
                  labels=conditional([q for q in transfer if q["labeled"]], answers),
                  diagnostic_cases=diagnostic, transfer_cases=transfer)
    archive(root/"scores", {"ablation.json": encode(result)}, replay)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    run(args.root, args.replay)
