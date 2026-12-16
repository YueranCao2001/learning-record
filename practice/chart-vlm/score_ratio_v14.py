"""Post-failure diagnostics on the already seen v12 panel. Never select a model here."""
import argparse
from itertools import combinations
from pathlib import Path

from build_ratio_v14 import ARMS, DAY, PANEL, check, encode, lines, load, panel, sha
from frequency_v13 import analyze
from score_origin_v13 import paired
from score_response_v4 import archive
from train_ratio_v14 import development

V12, V13 = DAY/"density-v12", DAY/"origin-v13"
MODELS = ("base", "local", *ARMS)
BASE_SCORE = "7b36ded719a22ae3950aaeff0755a6b7298c8692628bdde0b282aa26d4c04a20"
LOCAL_SCORE = "58a21f18fb605494852d65c553f35e24c0f307db31a2177ecea88b14bb5eda71"


def answers(differences, arm):
    """Condition on the observed answer. Wrong units count as strict errors."""
    result = {}
    for value, opposite in ((9, 10), (10, 9)):
        group = [r for r in differences if type(r["outputs"][arm]["observed"]) is int
                 and r["outputs"][arm]["observed"] == value]
        wrong = [r for r in group if not r["outputs"][arm]["correct"]]
        reverse = sum(r["expected"] == opposite for r in wrong)
        result[str(value)] = dict(total=len(group), correct=len(group)-len(wrong), wrong=len(wrong),
                                  wrong_opposite=reverse, wrong_other=len(wrong)-reverse)
    return result


def swaps(differences, before, after):
    """Partition persistent errors. A pure swap preserves the unit and changes just 9 <-> 10."""
    counts = dict(still_wrong=0, unchanged=0, nine_to_ten=0, ten_to_nine=0, other_change=0)
    directions = {(9, 10): "nine_to_ten", (10, 9): "ten_to_nine"}
    for row in differences:
        a, b = (row["outputs"][arm] for arm in (before, after))
        if a["correct"] or b["correct"]:
            continue
        counts["still_wrong"] += 1
        x, y = a["observed"], b["observed"]
        kind = "other_change"
        if a["observed_unit"] == b["observed_unit"]:
            if x == y and a["status"] == b["status"]:
                kind = "unchanged"
            elif type(x) is int and type(y) is int:
                kind = directions.get((x, y), kind)
        counts[kind] += 1
    return counts


def summarize(rows):
    rows = list(rows)
    differences = [r for r in rows if r["task"] == "difference"]
    comparisons, changes = {}, {}
    for a, b in combinations(MODELS, 2):
        name = a+"_to_"+b
        comparisons[name] = analyze(rows, a, b)
        changes[name] = swaps(differences, a, b)
        check(changes[name]["still_wrong"] == comparisons[name]["all"]["missed"], "unpaired errors")
    return dict(comparisons=comparisons, swaps=changes,
                answers={arm: answers(differences, arm) for arm in MODELS})


def seen(root, replay=False):
    dev = development(root, True)
    check(dev["may_check_transfer"] is False, "seen diagnostics require failed balanced development")
    previous = V12/"scores/panel.json"
    parents = V13/"scores/parents.json"
    check(sha(previous) == BASE_SCORE and sha(parents) == LOCAL_SCORE, "archived scores changed")
    manifest = PANEL/panel.MANIFEST
    original = load(previous)
    check(original["manifest"] == sha(manifest), "archived panel changed")
    adapters = dev["adapters"]
    folders = dict(base=(V12/"runs/base", None), local=(V13/"post/local", adapters["local"]))
    folders.update({arm: (root/"post"/arm, adapters[arm]) for arm in ARMS})
    rows, runs = paired(manifest, folders)
    check(runs["base"] == original["runs"]["base"] and runs["local"] == load(parents)["runs"]["local"],
          "archived run changed")
    report = dict(scope="Seen v12 panel only. Answers and swaps cover differences only. No selection.",
                  plan=dev["plan"], dev=sha(root/"scores/dev.json"), panel=sha(manifest), runs=runs,
                  **summarize(rows))
    archive(root/"scores", {"seen.json": encode(report), "seen.jsonl": lines(rows)}, replay)
    for key, result in report["comparisons"].items():
        print(key, "differences", result["all"]["correct"], "reads", result["probes"]["correct"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    seen(args.root, args.replay)
