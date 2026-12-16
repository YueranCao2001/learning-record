"""Post hoc error direction and direct-vs-two-read comparisons. Not a selection rule."""
import argparse
from collections import Counter
from pathlib import Path

from build_offset import encode
from build_operand_v9 import check, read, sha
from score_operand_v9 import ARMS, VIEWS, archive, score, transition


def breakdown(rows, arm, view):
    errors, swaps = [], []
    for r in rows:
        item = r[arm][view]
        probe = item["probes"]
        direct, given = item["direct"], item["given"]
        swaps.append((direct, {"correct":probe["program_correct"]}))
        if not given["correct"]:
            delta = given["observed"] - r["expected"] if type(given["observed"]) is int else None
            key = r["series_id"] + ("-a" if view == "axis" else "-b")
            errors.append(dict(case_id=key, tick_step=r["tick_step"], expected=r["expected"],
                               observed=given["observed"], signed_error=delta,
                               given_status=given["status"], direct_correct=direct["correct"],
                               both_read_exact=probe["both_read_exact"], named_correct=r[arm]["named"]["correct"]))
    histogram = Counter(str(e["signed_error"]) for e in errors)
    return dict(direct_to_program=transition(swaps), given_error_counts=dict(histogram), cases=errors)


def audit(root, replay):
    original = score(root, True)
    folder = root/"scores"
    pairs = folder/"paired.jsonl"
    rows = read(pairs)
    result = dict(scope="Exploratory only. No new inference, model choice or change to acceptance.",
                  paired_sha256=sha(pairs))
    for arm in ARMS:
        result[arm] = {}
        for view in VIEWS:
            x = breakdown(rows, arm, view)
            ref = original["all"][arm][view]
            swap = x["direct_to_program"]
            check(swap["kept"] + swap["gained"] == ref["program_correct"]
                  and swap["kept"] + swap["lost"] == ref["direct"]["correct"]
                  and len(x["cases"]) == ref["given"]["n"] - ref["given"]["correct"], "counts disagree")
            result[arm][view] = x
            print(arm, view, "direct -> program", swap, "supplied-value errors", x["given_error_counts"])
    archive(folder, {"errors.json":encode(result)}, replay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    audit(args.root, args.replay)
