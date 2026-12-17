"""Training-side screen, keeping the text teacher separate from all visual gates."""
import argparse
from pathlib import Path

from build_teacher_v29 import BLOCKS, PIN, build, checked_design
from prefix_triad_v23 import PLAIN
from score_controls_v28 import read_text
from transfer_layout_v19 import REFERENCE, REF_SHA, archive, check, encode, load, read_cases, read_run, sha


def decision(detail):
    keys = [q["case_id"] for q in detail]
    check(len(detail)==len(set(keys))==48,"expected all 48 scenes")
    totals = {k:sum(q[k]["status"]=="correct" for q in detail)
              for k in ("direct","arithmetic","given_text")}
    gains,losses,eligible = [],[],[]
    for q in detail:
        direct = q["direct"]["status"]=="correct"
        right = q["arithmetic"]["status"]=="correct"
        if right!=direct:
            (gains if right else losses).append(q["case_id"])
        if right and q["output"].startswith(PLAIN+str(q["expected"])):
            eligible.append(q["case_id"])
    return dict(totals=totals,eligible=eligible,gains=gains,losses=losses,
                may_train=totals["arithmetic"]>totals["direct"] and bool(eligible))


def screen(root,replay):
    design = checked_design()
    training,parts = build(root,True)
    adapter = design["parent"]
    check(sha(REFERENCE)==REF_SHA,"reference drift")
    runs,detail = {},[]
    path = root/"data/manifest.jsonl"
    visual,layout,runs["visual"] = read_run(root/"pre/visual",read_cases(path),load(REFERENCE),adapter,path)
    for block in BLOCKS:
        folder = root/"pre"/block
        answers,sizes,runs[block] = read_text(folder,root/"data"/(block+".jsonl"),adapter)
        raw = read_cases(folder/"predictions.jsonl")
        for q in parts[block]:
            if q["condition"]!="arithmetic":
                continue
            k,i = q["series_id"],q["case_id"]
            check(k==training[len(detail)]["case_id"] and q["expected"]==training[len(detail)]["expected"],
                  "training order drift")
            detail.append(dict(case_id=k,question=q["question"],expected=q["expected"],unit=q["unit"],
                               output=raw[i]["output"],input_tokens=sizes[i],visual_tokens=layout[k],
                               direct=visual[k]["formatted"],arithmetic=answers[i]["formatted"],
                               given_text=answers[k+"-given_text"]["formatted"]))
    result = dict(scope="Training side only. Compare frozen v27 on the same 48 comparisons.",
                  parent=adapter,design=PIN,script=sha(Path(__file__)),audit=sha(root/"data/audit.json"),
                  manifest=sha(path),runs=runs,**decision(detail),detail=detail)
    archive(root/"scores",{"screen.json":encode(result)},replay)
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    result = screen(args.root,args.replay)
    print(result["totals"],"eligible",len(result["eligible"]),"train",result["may_train"])
