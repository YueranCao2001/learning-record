"""Verify the frozen development selection and disjoint v3 inputs before an independent run."""
import argparse
import hashlib
from pathlib import Path

from build_offset import check, encode, load_json, sha256
from build_short_contrast import P, V3, read
from score_difference_v2 import group_cases, read_cases
from score_matched_gap import freeze

DAY = P / "results/2026-12-16"
HOLD = V3 / "data/holdout"
CANDIDATE = "69b2a06b55159654e33e8305160d1539200c2d4ccc172cf2cd70c514f5498ea9"
PROTOCOL = "396e4c769111cd47e782415fda892f7be29831a1b7b60de51f7079b3f2fedef5"


def preflight(adapter=None, panel=None, audit=None):
    check(sha256(DAY/"candidate.json") == CANDIDATE and
          load_json(DAY/"candidate.json") == freeze(DAY, adapter), "candidate not frozen")
    plan = P/"difference-protocol-v3.json"
    check(sha256(plan) == PROTOCOL, "changed selection protocol")
    saved = V3/"input-freeze.json"
    check(sha256(saved) == load_json(plan)["input_freeze_sha256"], "input freeze")
    if audit:
        check(audit.read_bytes() == saved.read_bytes(), "unexpected data audit")
    info = load_json(saved)
    for name, digest in info["sources_sha256"].items():
        check(sha256(P/name) == digest, "changed source: " + name)
    receipt = V3/"data/data-receipt.json"
    check(sha256(receipt) == info["data_receipt_sha256"], "data receipt")
    hashes = load_json(receipt)["splits"]["holdout"]["files_sha256"]
    merged = (HOLD/"manifest.jsonl").read_bytes() + (HOLD/"probes.jsonl").read_bytes()
    check(hashlib.sha256(merged).hexdigest() == hashes["combined.jsonl"], "merged holdout")
    for filename, digest in hashes.items():
        if filename != "combined.jsonl":
            check(sha256(HOLD/filename) == digest, filename)
        if panel:
            check(sha256(panel/filename) == digest, filename)
    cases, probes = (read_cases(HOLD/f) for f in ("manifest.jsonl", "probes.jsonl"))
    split, groups = group_cases(cases, probes)
    check(split == "holdout" and (len(cases), len(probes)) == (48, 32), "wrong split")
    if panel:
        for c in cases.values():
            check(sha256(panel/c["image_path"]) == c["image_sha256"], "wrong image")
    scopes = {}
    for path in [*sorted((DAY/"contrast/data").glob("*.jsonl")), DAY/"trio/data/matched.jsonl",
                 V3/"data/dev/manifest.jsonl", V3/"data/dev/probes.jsonl"]:
        rows = read(path)
        target = list((cases | probes).values())
        def field_set(entries, field):
            return {tuple(r[field]) if field == "values" else r[field] for r in entries if field in r}
        overlap = {k: len(field_set(rows, k) & field_set(target, k))
                   for k in ("image_sha256", "source_group", "question", "template_family", "values")}
        check(not any(overlap.values()), "holdout overlap: " + path.name)
        scopes[path.relative_to(P).as_posix()] = dict(sha256=sha256(path), rows=len(rows), intersections=overlap)
    check(len(scopes) == 7, "missing data")
    return dict(candidate=CANDIDATE, config=load_json(DAY/"candidate.json")["adapter_sha256"],
                protocol=PROTOCOL, input_freeze=sha256(saved), holdout=hashes, split=split,
                group_counts={name: len(ids) for name, ids in groups.items()}, isolation=scopes,
                gates="All original nine and seven incremental checks on the same candidate; no reselection.",
                reload="A separate process repeats the 80 candidate outputs. Compare text, token counts and grids.",
                publication="Requires all gates, local reproducibility and subsequent private Hub readback.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for opt in ("adapter", "panel", "audit", "out"):
        cli.add_argument("--"+opt, type=Path, required=True)
    args = cli.parse_args()
    meta = preflight(args.adapter, args.panel, args.audit)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/"before.json").write_bytes(encode(meta))
    print(meta["split"], meta["group_counts"])
