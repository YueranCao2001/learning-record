"""Paired effects and strict transfer on one precommitted arm. Never promote a control."""
import argparse
from pathlib import Path

from build_density_v12 import PANEL, panel
from effects_v12 import effects
from score_dev import read_cases
from score_operand_v9 import compact
from score_prompt_v10 import read_run
from score_stop_v7 import PANELS, compare, exact_reload, regression_ok
from train_density_v12 import ARMS, PLAN, archive, check, development, encode, load, sha
from build_triangle_v11 import DAY, lines

PIN = "34008f8cf7990fe8ce8565db3594cb5402ddd0dd5533dc78501d20a32c0cf88d"


def decision(result, fresh):
    passed = {k:result[k]["correct"]["both"]>=result[k]["correct"]["base"] for k in ("axis","labels","probes")}
    delta = {k:result[k]["control_to_both"]["net"] for k in ("short","axis_short","labels_short")}
    return dict(transfer=passed if fresh else None,
                descriptive_support=delta["short"]>0 and min(delta.values())>=0,
                allow_regression=fresh and all(passed.values()))


def score(root, replay):
    check(sha(PLAN)==PIN,"unregistered comparison")
    dev = development(root,True)
    fresh = dev["may_check_transfer"]
    manifest = (PANEL if fresh else DAY/"panel-v11/data")/panel.MANIFEST
    cases = read_cases(manifest)
    reference = load(DAY/"operand-v9/visual/base/run-receipt.json")
    models,runs = {},{}
    for arm in ("base",*ARMS):
        folder = root/"runs"/arm if fresh or arm!="base" else DAY/"triangle-v11/runs/base"
        scores,layout,runs[arm] = read_run(folder,cases,reference,dev["adapters"].get(arm),manifest)
        if arm=="base":
            before = layout
        check(layout==before,"changed inputs")
        models[arm] = scores
    pairs = []
    for key,c in cases.items():
        fields = ("case_id","scene","chart_type","tick_step","value_labels","task","role","expected","unit")
        row = {k:c[k] for k in fields}
        row["outputs"] = {arm:compact(results[key]) for arm,results in models.items()}
        pairs.append(row)
    result = effects(pairs)
    check([result[k]["n"] for k in ("axis","labels","probes","short")]==[48,48,96,76],"unexpected strata")
    report = dict(plan=PIN,development=sha(root/"scores/dev.json"),manifest=sha(manifest),
                  panel="new values, v11 questions" if fresh else "v11 seen diagnostics only",
                  runs=runs,effects=result,**decision(result,fresh))
    archive(root/"scores",{"panel.json":encode(report),"panel.jsonl":lines(pairs)},replay)
    for k in ("axis","labels","probes","short","regular"):
        print(k,result[k]["correct"])
    print("Descriptive support:",report["descriptive_support"],"Transfer:",report["transfer"])
    return report


def regression(root,replay):
    result = score(root,True)
    check(result["allow_regression"],"transfer failed")
    adapter = load(root/"scores/dev.json")["adapters"]["both"]
    repeat = exact_reload(root/"dev/both",root/"repeat",adapter)
    verdict,files = {},{}
    for name,(data,base) in PANELS.items():
        report,paired,gaps = compare(data,base,root/"regression"/name,adapter)
        verdict[name] = regression_ok(report)
        files.update({name+".json":encode(report),name+".jsonl":lines(paired),name+"-gaps.jsonl":lines(gaps)})
    outcome = dict(repeat=repeat,regression=verdict,transfer=sha(root/"scores/panel.json"),
                   adapter=adapter,may_open_fresh=not repeat["changed"] and all(verdict.values()))
    files["regression.json"] = encode(outcome)
    archive(root/"scores",files,replay)
    print("Repeat:",repeat["changed"],"Regression:",verdict,"May open fresh:",outcome["may_open_fresh"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--regression",action="store_true")
    args = parser.parse_args()
    (regression if args.regression else score)(args.root,args.replay)
