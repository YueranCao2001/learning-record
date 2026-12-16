"""Trace case-wise differences for today's matched training runs. No additional generation."""
import argparse
from pathlib import Path

from build_offset import encode
from build_short_contrast import check, lines, read, sha
from score_difference_v2 import diagnose
from score_halfstep_v8 import DAY, archive, load, read_cases, parse
from score_response_v4 import V3
from train_anchor_v4 import pool
from train_local_gaps_v8 import OLD, score
from plot_halfstep_v8 import matrix


def observations(folder,cases,probes):
    raw = read_cases(folder/"predictions.jsonl")
    scores = parse(cases|probes,raw)
    report = {}
    for key,case in cases.items():
        if case["task"]!="difference":
            continue
        answer = scores[key]["formatted"]
        high,low = [scores[key+"-"+s]["formatted"] for s in ("high","low")]
        detail = diagnose(key,case,scores)
        report[key] = dict(direct=answer["observed"],high=high["observed"],low=low["observed"],
                           strict=answer["status"]=="correct",both_exact=detail["both_read_exact"],
                           all_three=all(d["status"]=="correct" for d in (answer,high,low)),
                           computed=detail["difference"],computation_correct=detail["program_correct"],
                           cancellation=detail["cancellation"])
    check(len(report)==12,"development differences")
    return raw,report


def compare_steps(reference,current,modified):
    diff = [x["step"] for x,y in zip(reference["step_logs"],current["step_logs"],strict=True) if x!=y]
    updates = [x["step"] for x in current["step_logs"] if x["case_id"] in modified]
    check(len(updates)==20 and diff and updates[0]==diff[0],"unexpected divergence")
    check(reference["parameter_sha256_after"]!=current["parameter_sha256_after"],"same weights")
    return dict(changed_examples=updates, first_training_log_difference=diff[0],
                final_parameters_differ=True, identical_initial_parameters=True)


def audit(root,diagnosis,replay):
    result = score(root,diagnosis,True)
    check(not result["may_check_transfer"],"failed development required")
    check((diagnosis/"scores/triples.svg").read_bytes()==matrix(diagnosis/"scores"),"matrix drift")
    prior = load(OLD/"train/spread/train-receipt.json")
    current = load(root/"train/local/train-receipt.json")
    changed = {r["case_id"] for r in load(root/"data/audit.json")["changed"]}
    training = compare_steps(prior,current,changed)
    cases,probes = [read_cases(V3/"data/dev"/f) for f in ("manifest.jsonl","probes.jsonl")]
    paths = dict(base=V3/"dev/base",full=DAY/"mask-v6/dev/full",spread=OLD/"dev/spread",local=root/"dev/local")
    texts,values,totals = {},{},{}
    for arm,path in paths.items():
        texts[arm],values[arm] = observations(path,cases,probes)
        totals[arm] = {k:sum(r[k] for r in values[arm].values()) for k in
                       ("strict","both_exact","all_three","computation_correct","cancellation")}
    controls = [r for r in pool()[:128] if r["expected"]==9]
    trial = [r for r in read(root/"data/manifest.jsonl")[:128] if r["expected"]==9]
    support = dict(original_rows=len(controls),original_images=len({r["image_sha256"] for r in controls}),
                   new_rows=len(trial),new_images=len({r["image_sha256"] for r in trial}),
                   new_operands=sorted({tuple(r["operands"]) for r in trial}))
    differences = {part:[k for k in table if texts["spread"][k]["output"]!=texts["local"][k]["output"]]
                   for part,table in (("primary",cases),("probes",probes))}
    joined = [dict(case_id=k, pair=cases[k]["pair_id"], tick=cases[k]["tick_step"], marked=cases[k]["value_labels"],
                   operands=cases[k]["operands"], expected=cases[k]["expected"], **{a:r[k] for a,r in values.items()})
              for k in values["local"]]
    report = dict(scope="Offline development attribution. No additional evaluation or model selection.",
                  decision=sha(root/"scores/dev.json"),training=training,
                  raw_changes=differences,metrics=totals,nine_support=support,
                  predictions={a:sha(d/"predictions.jsonl") for a,d in paths.items()})
    archive(root/"scores",{"audit.json":encode(report),"operands.jsonl":lines(joined)},replay)
    print(differences,totals,support)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--diagnosis",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    audit(args.root,args.diagnosis,args.replay)
