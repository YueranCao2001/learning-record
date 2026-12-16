"""Measure the review workload separately, after computing flags from unlabelled responses."""
import argparse
from pathlib import Path

from build_short_contrast import check, lines, read, sha
from build_offset import encode
from review_chart_gaps import flags
from score_response_v4 import V3, archive
from score_difference_v2 import group_cases, read_cases, score_run


def measure(root, replay):
    folder = root/"follow"
    results = {}
    files = {}
    for split, src, n in (("dev", folder/"dev/names", 12), ("holdout", folder/"regression", 16)):
        path = src/"predictions.jsonl"
        warnings = flags(read(path), n)
        data = V3/"data"/split
        main, probes = [read_cases(data/f) for f in ("manifest.jsonl", "probes.jsonl")]
        _, groups = group_cases(main, probes)
        check({r["case_id"] for r in warnings} == set(groups["difference"]), "review coverage")
        answers, _ = score_run(src, main, probes, groups)
        failures = {k for k in groups["difference"] if answers[k]["raw"]["status"] != "correct"}
        flagged = {x["case_id"] for x in warnings if x["needs_review"]}
        results[split] = dict(total=n, reviewed=len(flagged), wrong=len(failures), caught=sorted(flagged & failures),
                              false_alarms=sorted(flagged - failures), missed=sorted(failures - flagged),
                              predictions_sha256=sha(path))
        files[split+".jsonl"] = lines(warnings)
    files["review.json"] = encode(dict(scope="Retrospective only. No replacement or scoring changes.",
                                       panels=results, script=sha(Path(__file__).with_name("review_chart_gaps.py"))))
    archive(root/"review", files, replay)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    print(measure(args.root, args.replay))
