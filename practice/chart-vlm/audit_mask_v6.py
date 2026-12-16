"""Attribute transfer changes after the terminal diagnostic. Do not rerank checkpoints."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from build_offset import encode
from build_short_contrast import check, lines, read, sha
from score_dev import read_cases
from score_follow_v4 import verify_inputs
from score_mask_v6 import P, archive, change, verify_training
from score_transfer_v6 import COMBINED, DATA, groups, parse, run, summarize


def analyze(root, replay):
    decision = run(root,True)
    check(not decision["may_check_regression"], "failed diagnostic only")
    records, _ = verify_training(root,True)
    main, extra = DATA/"manifest.jsonl", DATA/"probes.jsonl"
    cases, probes = read_cases(main), read_cases(extra)
    sets = groups(cases,probes)
    base = root/"transfer/base"
    signature = [(r["case_id"],r["input_tokens"],r["image_grid_thw"]) for r in read(base/"predictions.jsonl")]
    assessed = read(root/"scores/transfer.jsonl")
    tables = {k:{r["case_id"]:r["outputs"][k] for r in assessed} for k in ("names","read","rehearsed")}
    metrics, evidence = dict(decision["metrics"]), {}
    for arm in ("anchor","full"):
        path = root/"post"/arm
        args = SimpleNamespace(manifest=main,protocol=P/"release-protocol-v1.json",base=base,candidate=path)
        verified = verify_inputs(args,extra,72)
        check(verified["combined_manifest_sha256"]==COMBINED and
              verified["adapter_sha256"]==records[arm]["artifact_sha256"],"different weights or inputs")
        source = path/"predictions.jsonl"
        predictions = read_cases(source)
        check([(k,r["input_tokens"],r["image_grid_thw"]) for k,r in predictions.items()]==signature,"inputs")
        tables[arm] = parse(cases | probes, predictions)
        metrics[arm] = summarize(cases,sets,tables[arm])
        evidence[arm] = dict(receipt=sha(path/"run-receipt.json"),predictions=sha(source))
        print(arm,[metrics[arm][k]["strict"] for k in ("axis","labels","difference","probes")])
    contrasts = {}
    for before,after in (("names","anchor"),("names","full"),("anchor","full"),
                         ("anchor","read"),("full","rehearsed"),("read","rehearsed")):
        key = before+"_to_"+after
        contrasts[key] = {}
        for subset in ("difference","probes"):
            pair = [{k:tables[arm][k]["formatted"] for k in sets[subset]} for arm in (before,after)]
            contrasts[key][subset] = change(*pair)
    report = dict(decision_sha256=sha(root/"scores/transfer.json"),
                  scope="Post-decision attribution only. No replacement selection.",
                  evidence=evidence,metrics=metrics,changes=contrasts)
    joined = [dict(case_id=k,expected=row["expected"],unit=row["unit"],
                   outputs={arm:tables[arm][k]["formatted"] for arm in ("names","anchor","read","full","rehearsed")})
              for k,row in (cases | probes).items()]
    archive(root/"post",{"audit.json":encode(report),"paired.jsonl":lines(joined)},replay)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    analyze(args.root,args.replay)
