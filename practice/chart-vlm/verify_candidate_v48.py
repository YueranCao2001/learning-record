"""Read-only release progress for v48. Recompute all completed local gates before reporting.

No sampling, candidate selection changes, network access or uploads.
Use --require-local-pass for an exit status suitable for an automated preflight.
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

from score_contrast_v48 import development
from transfer_contrast_v48 import ARM, DAY, panel, score, reload_check, regression, check, sha
from vision_v48 import saved_hashes


def result(stages,stop,reason,**facts):
    return dict(stages=stages,stop=stop,reason=reason,**facts)


def validate_order(paths):
    # Do not hide results present after a missing check.
    missing=False
    for name,path in paths:
        exists=path.is_file()
        check(not (missing and exists),"out of order: "+name)
        missing |= not exists


def verify(root,local_weights=False,weights_root=None):
    folder=root/"scores"
    records=[(name,folder/(name+".json")) for name in ("dev","transfer","reload","regression")]
    records.append(("independent",root/"independent/decision.json"))
    validate_order(records)
    stages={}
    facts=dict(local_pass=False)
    def stop(i,why):
        if why=="failed":
            check(not any(path.exists() for _,path in records[i+1:]),"evidence after veto")
        return result(stages,records[i][0],why,**facts)

    if not records[0][1].exists():
        return stop(0,"pending")
    dev=development(root,True)
    stages["dev"]=dev["may_check_transfer"]
    if not stages["dev"]:
        return stop(0,"failed")
    check(dev["candidate"]==ARM,"invalid selected branch")
    adapter=dev["adapters"][ARM]
    facts.update(checkpoint=dev["checkpoint"],artifact_sha256=adapter)
    if local_weights or weights_root is not None:
        from score_contrast_v48 import load
        for name in (dev["checkpoint"],ARM):
            src=(weights_root or root)/"train"/name
            check(all(sha(src/"adapter"/k)==digest for k,digest in adapter.items()),"weight digest drift")
            check(saved_hashes(src/"adapter")==load(root/"train"/name/"train-receipt.json")["factors_after"],
                  "weight tensor mismatch")
        facts["local_weights_verified"]=True
    if not records[1][1].exists():
        return stop(1,"pending")
    frozen=panel(root)
    transfer=score(root,frozen,True)
    check(transfer["adapter"]==adapter,"transfer weights differ")
    stages["transfer"]=transfer["transfer_checks"]
    facts["transfer_detail"]={name:entry["formatted"]["correct"] for name,entry in transfer["metrics"].items()}
    if not transfer["may_check_reload"]:
        return stop(1,"failed")
    if not records[2][1].exists():
        return stop(2,"pending")
    reload=reload_check(root,transfer,True)
    stages["reload"]=reload["may_check_regression"]
    if not reload["may_check_regression"]:
        return stop(2,"failed")
    if not records[3][1].exists():
        return stop(3,"pending")
    verdict=regression(root,reload,True)
    stages["regression"]=verdict["regression"]
    if not verdict["may_open_fresh"]:
        return stop(3,"failed")
    if not records[4][1].exists():
        return stop(4,"pending")
    from score_release_v48 import evaluate
    report=evaluate(root,root.parent/"fresh-v48",True)
    decision=report["decision"]
    stages["independent"]=decision["passed"]
    stages["identical"]=report["reload"]["identical"]
    if not decision["local_pass"]:
        return stop(4,"failed")
    check(list(decision["passed"])==[9,7] and stages["identical"]==80,"partial acceptance")
    facts["local_pass"]=True
    return result(stages,"private_hub","requires_separate_verification",**facts)


if __name__=="__main__":
    cli=argparse.ArgumentParser(allow_abbrev=False,description=__doc__)
    cli.add_argument("--root",type=Path,default=DAY/"contrast-v48")
    cli.add_argument("--local-weights",action="store_true")
    cli.add_argument("--weights-root",type=Path,help="Separate runtime root containing train/*/adapter")
    cli.add_argument("--require-local-pass",action="store_true")
    args=cli.parse_args()
    with contextlib.redirect_stdout(io.StringIO()):
        report=verify(args.root,args.local_weights,args.weights_root)
    print(json.dumps(report,indent=2))
    if args.require_local_pass and not report["local_pass"]:
        raise SystemExit(2)
