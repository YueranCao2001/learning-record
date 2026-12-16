"""Fixed v13 comparisons. A known panel is never release or fresh transfer evidence."""
import argparse
from pathlib import Path

from build_density_v12 import PANEL, panel
from frequency_v13 import TOP_FIVE, analyze
from score_dev import read_cases
from score_operand_v9 import compact
from score_prompt_v10 import read_run
from train_origin_v13 import PLAN,V3,V8,V12,archive,check,development,encode,load,read,screen,sha
from build_triangle_v11 import DAY,lines

PIN = "1a9c5376257af3905701ff1f53533b4fac1cf553350cb36ef74786a94fd2d79c"


def paired(manifest,folders):
    cases = read_cases(manifest)
    check(len(cases)==192 and sha(PLAN)==PIN and list(TOP_FIVE)==load(PLAN)["top_five"],"protocol drift")
    reference = load(DAY/"operand-v9/visual/base/run-receipt.json")
    scores,runs = {},{}
    layouts = []
    for name,(folder,adapter) in folders.items():
        result,layout,runs[name] = read_run(folder,cases,reference,adapter,manifest)
        layouts.append(layout)
        scores[name] = result
    check(all(layout==layouts[0] for layout in layouts),"model inputs differ")
    items = []
    for key,c in cases.items():
        r = {k:c[k] for k in ("case_id","scene","task","value_labels","tick_step","chart_type","role","expected","unit")}
        r["outputs"] = {name:compact(s[key]) for name,s in scores.items()}
        items.append(r)
    return items,runs


def interpretation(total,dev_passed):
    before,after = (total["errors"][k]["in_top_five"] for k in ("both","restart"))
    return dict(fewer_frequent_errors=after<before, useful=after<before and total["net"]>0,
                may_blend=not dev_passed and min(total["gained"],total["lost"])>0)


def seen(root,replay):
    dev = development(root,True)
    original = load(V12/"scores/panel.json")
    manifest = PANEL/panel.MANIFEST
    check(original["manifest"]==sha(manifest),"unmatched panel")
    folders = dict(base=(V12/"runs/base",None),
                   both=(V12/"runs/both",load(V12/"scores/dev.json")["adapters"]["both"]),
                   restart=(root/"seen/restart",dev["adapter"]))
    rows,runs = paired(manifest,folders)
    check(all(runs[k]==original["runs"][k] for k in ("base","both")),"archived run changed")
    same = analyze(rows,"both","restart")
    report = dict(scope="Previously seen v12 questions, diagnostic only.",plan=PIN,runs=runs,
                  dev=sha(root/"scores/dev.json"),panel=sha(manifest),matched=same,
                  against_base=analyze(rows,"base","restart"),**interpretation(same["all"],dev["may_check_transfer"]))
    archive(root/"scores",{"seen.json":encode(report),"seen.jsonl":lines(rows)},replay)
    print("Seen comparison:",same["all"]["correct"],same["all"]["errors"],"May blend:",report["may_blend"])
    return report


def midpoint_dev(root,replay):
    from blend_origin_v13 import replay as load_midpoint
    check(seen(root,True)["may_blend"],"no midpoint authorized by comparison")
    adapter = load_midpoint(root)["artifact_sha256"]
    paths = dict(base=V3/"dev/base",midpoint=root/"dev/midpoint")
    report,paired_rows = screen(paths,dict(midpoint=adapter),load(PLAN.parent/"response-plan-v4.json"))
    report.update(plan=PIN,receipt=sha(root/"blend/receipt.json"),adapter=adapter,
                  may_check_transfer=report["selected"]=="midpoint")
    archive(root/"scores",{"midpoint.json":encode(report),"midpoint.jsonl":paired_rows},replay)
    print("Midpoint development:",report["original"]["checks"]["midpoint"],
          "May open fresh panel:",report["may_check_transfer"])
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--midpoint",action="store_true")
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    (midpoint_dev if args.midpoint else seen)(args.root,args.replay)
