"""Preflight and score the pre-frozen fresh panel, with a separate 80-answer replay."""
import argparse
from pathlib import Path

from build_short_contrast import check, sha, lines, read
from build_offset import encode
from score_response_v4 import archive, FRESH, load
from score_follow_v4 import compare
from score_independent import decision
from read_rehearsal_v4 import regression

PIN = "072b60ba4894357834644a265ffdefe8023245ac91493c492e558db6887e75bc"


def preflight(root, disk=None, adapter=None):
    report = regression(root, True)
    check(report["may_open_fresh"] and sha(root/"candidate.json") == PIN, "regression gate")
    candidate = load(root/"candidate.json")
    check(sha(root/"reads/scores/selection.json") == candidate["dev"] and
          sha(root/"reads/train/read/train-receipt.json") == candidate["train"] and
          report["verified"]["adapter_sha256"] == candidate["adapter"], "development freeze")
    check(sha(FRESH/"input-freeze.json") == candidate["fresh"], "fresh freeze")
    freeze = load(FRESH/"input-freeze.json")
    if disk is not None:
        for key, digest in candidate["adapter"].items():
            check(sha(adapter/key) == digest, "weight drift")
        check(sha(disk/"input-freeze.json") == candidate["fresh"], "input provenance")
        for name in ("data", "rebuild"):
            directory = disk/name/"holdout"
            check({f.relative_to(directory).as_posix(): sha(f) for f in directory.rglob("*")
                   if f.is_file()} == freeze["files_sha256"], "fresh inputs changed")
    return dict(candidate=PIN, adapter=candidate["adapter"], inputs=candidate["fresh"],
                veto=sha(root/"reads/scores/regression.json"), can_run=True)


def evaluate(root, replay):
    path = root/"independent"
    before = preflight(root)
    check(encode(before) == (path/"before.json").read_bytes(), "preflight mismatch")
    data = FRESH/"data/holdout"
    report, paired, gaps = compare(data, path/"base", path/"candidate", before["adapter"])
    compare(data, path/"base", path/"repeat", before["adapter"])
    streams = [read(path/name/"predictions.jsonl") for name in ("base", "candidate", "repeat")]
    check(all(len(s) == 80 for s in streams), "incomplete repeat")
    drift = []
    for b, c, r in zip(*streams, strict=True):
        check(all(b[k] == c[k] == r[k] for k in ("case_id", "input_tokens", "image_grid_thw")), "input drift")
        if c["output"] != r["output"] or c["generated_tokens"] != r["generated_tokens"]:
            drift.append(c["case_id"])
    count = 80-len(drift)
    report.update(decision=decision(report["original"], report["additional"], count),
                  reload=dict(identical=count, changed=drift), preflight=before,
                  evidence={n: {f:sha(path/n/f) for f in ("predictions.jsonl", "run-receipt.json")}
                            for n in ("base", "candidate", "repeat")})
    archive(path, {"decision.json": encode(report), "paired.jsonl": lines(paired),
                   "gaps.jsonl": lines(gaps)}, replay)
    print(report["decision"], count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.data and args.adapter:
        info = preflight(args.root, args.data, args.adapter)
        archive(args.root/"independent", {"before.json": encode(info)}, False)
    else:
        evaluate(args.root, args.replay)
