"""Replay the v65 paired-read schedule and every recorded acceptance gate offline."""
import argparse
import contextlib
import score_repair_v65 as trainer
import io
import json
from pathlib import Path

from score_pairs_v49 import verify_saved
from score_repair_v65 import load, check, P
from verify_candidate_v48 import result, validate_order

DAY=P/"results/2026-12-21"


def verify(root, weights_root=None):
    check(root.name in trainer.STOPS,"unknown candidate directory")
    arm,version=root.name.split("-")
    records=[(name,root/"scores"/(name+".json")) for name in ("dev","transfer","reload","regression")]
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
    dev=trainer.development(root,True)
    stages["dev"]=dev["may_check_transfer"]
    trial_scores=load(root/"scores/checkpoints.json")
    facts["development_passes"]={k:sum(1 for c in v["changes"].values() if c["passed"])
                                for k,v in trial_scores["original"]["checks"].items()}
    if weights_root is not None:
        names=list(trainer.STOPS[root.name])
        if stages["dev"]:
            names.append(arm)
        for name in names:
            src=weights_root/"train"/name/"adapter"
            verify_saved(src,load(root/"train"/name/"train-receipt.json"))
        facts.update(local_weights_verified=True,artifacts_checked=len(names))
    if not stages["dev"]:
        check(dev["candidate"] is None and not (root/"train"/arm).exists(),"candidate after veto")
        return stop(0,"failed")
    check(dev["candidate"]==arm and trial_scores["selected"]==dev["checkpoint"],"wrong candidate")
    adapter=dev["adapters"][arm]
    facts.update(checkpoint=dev["checkpoint"],artifact_sha256=adapter)
    if not records[1][1].exists():
        return stop(1,"pending")
    import transfer_repair_v65 as tool
    frozen=tool.panel(root)
    transfer=tool.score(root,frozen,True)
    check(transfer["adapter"]==adapter,"transfer weights differ")
    stages["transfer"]=transfer["transfer_checks"]
    facts["transfer_detail"]={name:entry["formatted"]["correct"] for name,entry in transfer["metrics"].items()}
    if not transfer["may_check_reload"]:
        return stop(1,"failed")
    if not records[2][1].exists():
        return stop(2,"pending")
    reload=tool.reload_check(root,transfer,True)
    stages["reload"]=reload["may_check_regression"]
    if not stages["reload"]:
        return stop(2,"failed")
    if not records[3][1].exists():
        return stop(3,"pending")
    verdict=tool.regression(root,reload,True)
    stages["regression"]=verdict["regression"]
    if not verdict["may_open_fresh"]:
        return stop(3,"failed")
    if not records[4][1].exists():
        return stop(4,"pending")
    from score_release_binding_v55 import evaluate
    report=evaluate(root,root.parent/("fresh-"+version),True)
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
    cli.add_argument("--root",type=Path,default=DAY/"repair-v65")
    cli.add_argument("--weights-root",type=Path,help="Separate runtime root containing train/*/adapter")
    cli.add_argument("--require-local-pass",action="store_true")
    args=cli.parse_args()
    with contextlib.redirect_stdout(io.StringIO()):
        report=verify(args.root,args.weights_root)
    print(json.dumps(report,indent=2))
    if args.require_local_pass and not report["local_pass"]:
        raise SystemExit(2)
