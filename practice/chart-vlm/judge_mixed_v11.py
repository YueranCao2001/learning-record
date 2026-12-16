"""Verify the one mixed-task candidate before separately checking transfer and regression."""
import argparse
from pathlib import Path

from score_stop_v7 import PANELS, compare, regression_ok, exact_reload
from score_triangle_v11 import PIN, P, archive, baseline, check, encode, lines, sha, transfer
from train_mixed_v11 import score as development

WRAPPER = "301bb56ffa8c8a75911cbdc8e37bc67a50255a4e42b9b5ee91c17378c5f98dec"


def judge(root, mixed, replay):
    check(sha(P/"train_mixed_v11.py")==WRAPPER, "unexpected candidate")
    screen = development(mixed,True)
    baseline(root,True)
    check(screen["may_check_transfer"],"development failed")
    return transfer(root,screen["adapter"],sha(mixed/"scores/dev.json"),replay)


def regression(root,mixed,replay):
    report = judge(root,mixed,True)
    check(report["allow_regression"],"transfer failed")
    adapter = development(mixed,True)["adapter"]
    repeat = exact_reload(mixed/"dev/mixed",mixed/"repeat",adapter)
    verdict,files = {},{}
    for name,(panel,base) in PANELS.items():
        info,paired,gaps = compare(panel,base,mixed/"regression"/name,adapter)
        verdict[name] = regression_ok(info)
        files.update({name+".json":encode(info),name+".jsonl":lines(paired),name+"-gaps.jsonl":lines(gaps)})
    result = dict(scope="Already seen v3-v5 regression only. Not a release decision.",
                  plan=PIN,adapter=adapter,repeat=repeat,transfer=sha(root/"transfer/summary.json"),
                  regression=verdict,may_open_fresh=not repeat["changed"] and all(verdict.values()))
    files["regression.json"] = encode(result)
    archive(mixed/"scores",files,replay)
    print("Repeat changed:",repeat["changed"],"Regression:",verdict,"May open fresh:",result["may_open_fresh"])
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--mixed",type=Path,required=True)
    parser.add_argument("--regression",action="store_true")
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    (regression if args.regression else judge)(args.root,args.mixed,args.replay)
