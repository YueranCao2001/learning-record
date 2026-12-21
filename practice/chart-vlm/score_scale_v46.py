"""v46 fixed-adapter diagnostic. Three independent answers for each of four matched displays."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from build_scale_v46 import PLAN, SIZE, VIEWS, build
from score_adjacent_v41 import ROLES, triplet
from score_dev import read_cases
from score_transfer_v6 import parse
from transfer_layout_v19 import REFERENCE, REF_SHA, archive, check, encode, lines, load, sha

CONTRASTS = {"resolution_8": ("s1","s2"), "resolution_20": ("d1","d2"),
             "density_1x": ("s1","d1"), "density_2x": ("s2","d2")}
METRICS = ("reads","both","direct","all_three","over")


def validated_rows(cases, preds, receipt, reference, adapter, manifest_sha):
    # score_prompt_v10.read_run assumes a fixed 30x48 grid. Preserve its receipt
    # and order checks but validate the actual processor grid for each resolution.
    for key in ("model_id","revision","weight_sha256","runner_sha256","model_config","software","generation"):
        check(receipt[key]==reference[key], "unexpected inference setting: "+key)
    check(receipt["adapter_sha256"]==adapter and receipt["manifest_sha256"]==manifest_sha
          and receipt["cases"]==len(cases)==96, "wrong run, model or manifest")
    answers = parse(cases,preds)
    lengths, rows = {}, []
    for key,q in cases.items():
        r = preds[key]
        grid = r["image_grid_thw"]
        check(grid==q["grid"] and all(type(v) is int for v in grid) and grid[0]==1
              and [grid[2]*16,grid[1]*16]==q["size"], "unexpected visual grid")
        visual = grid[1]*grid[2]//4
        total,generated = r["input_tokens"], r["generated_tokens"]
        check(type(total) is int and total>visual and type(generated) is int and
              1<=generated<=receipt["generation"]["max_new_tokens"], "invalid token counts")
        prompt = q["scene"],q["role"]
        check(lengths.setdefault(prompt,total-visual)==total-visual, "unmatched text token length")
        rows.append(dict(q,outputs={"parent":answers[key]},image_grid_thw=grid,
                         visual_tokens=visual,input_tokens=total,generated_tokens=generated))
    return rows


def matched_scenes(rows):
    groups = defaultdict(lambda: defaultdict(dict))
    for q in rows:
        i,v,k = q["scene"],q["variant"],q["role"]
        check(type(i) is int and v in VIEWS and k in ROLES and k not in groups[i][v], "invalid role")
        cells,s = VIEWS[v]
        check((q["cells"],q["scale"])==(cells,s) and q["tick_step"]*cells==q["top_tick"]==160
              and q["size"]==[s*d for d in SIZE] and q["value_labels"] is False, "bad view")
        check(q["task"]==("difference" if k=="diff" else "read"), "incorrect task")
        groups[i][v][k] = q
    check(set(groups)==set(range(1,9)), "scene coverage")
    scenes, images = [], set()
    for i,views in sorted(groups.items()):
        check(set(views)==set(VIEWS) and all(set(g)==set(ROLES) for g in views.values()), "missing view")
        base = views["s1"]
        truth = {k:base[k]["expected"] for k in ROLES}
        check(truth["high"]-truth["low"]==truth["diff"]>0, "bad difference")
        scores = {}
        for v in VIEWS:
            view = views[v]
            image = view["diff"]["image_sha256"]
            check(image not in images, "duplicate image")
            images.add(image)
            for role,q in view.items():
                check(q["image_sha256"]==image and all(q[k]==base[role][k] for k in
                      ("question","expected","values","unit","labels","chart_type","color","operands","indices")),
                      "unmatched image or question")
            item = triplet(view,"parent")
            d = item["values"]["diff"]
            item.update(over=d is not None and d>truth["diff"],under=d is not None and d<truth["diff"],
                        unusable=d is None)
            scores[v] = item
        scenes.append(dict(scene=i,chart=base["diff"]["chart_type"],truth=truth,variants=scores))
    return scenes


def summarize(items):
    counts = {k:sum(item[k] for item in items) for k in items[0] if k!="values"}
    check(sum(counts[k] for k in ("over","under","direct","unusable"))==len(items), "bias partition")
    return dict(n=len(items),read_n=2*len(items),question_n=3*len(items),**counts,
                direct_given_both=dict(hits=counts["all_three"],n=counts["both"]))


def contrast(scenes, before, after):
    result = {}
    for metric in METRICS:
        shifts = {str(s["scene"]):int(s["variants"][after][metric])-int(s["variants"][before][metric])
                  for s in scenes}
        net = sum(shifts.values())
        leave = {k:net-d for k,d in shifts.items()}
        result[metric] = dict(delta=net,by_scene=shifts,
                              gained=[int(k) for k,d in shifts.items() if d>0],
                              lost=[int(k) for k,d in shifts.items() if d<0],
                              leave_one_out=leave,minimum=min(leave.values()),maximum=max(leave.values()))
    return dict(before=before,after=after,**result)


def stability(scenes, views):
    stable = {"high":0,"low":0,"diff":0}
    exact = {k:0 for k in ("high","low","direct","both","all_three")}
    for scene in scenes:
        items = [scene["variants"][v] for v in views]
        for role in ROLES:
            values = {q["values"][role] for q in items}
            stable[role] += len(values)==1 and None not in values
        for k in exact:
            exact[k] += all(q[k] for q in items)
    return dict(n=len(scenes),constant_valid=stable,correct_in_every_view=exact)


def evaluate(rows):
    scenes = matched_scenes(rows)
    views, grids = {}, {}
    for v in VIEWS:
        items = [s["variants"][v] for s in scenes]
        views[v] = summarize(items)
        records = [q for q in rows if q["variant"]==v]
        grids[v] = dict(grid=records[0]["image_grid_thw"],pixels_wh=records[0]["size"],
                        visual_tokens=records[0]["visual_tokens"],
                        input_tokens=dict(sorted(Counter(q["input_tokens"] for q in records).items())))
    paired = {name:contrast(scenes,*pair) for name,pair in CONTRASTS.items()}
    stable = {name:stability(scenes,pair) for name,pair in CONTRASTS.items()}
    stable["all"] = stability(scenes,VIEWS)
    interactions = {k:paired["resolution_20"][k]["delta"]-paired["resolution_8"][k]["delta"]
                    for k in METRICS}
    return dict(by_view=views,processor=grids,paired=paired,stable=stable,
                extra_resolution_gain_at_20_vs_8=interactions,scenes=scenes)


def score(root,replay=False):
    audit = build(root)
    plan = load(PLAN)
    manifest = root/"data/manifest.jsonl"
    receipt,pred = root/"parent/run-receipt.json",root/"parent/predictions.jsonl"
    check(sha(REFERENCE)==REF_SHA and sha(manifest)==audit["manifest"], "inputs drift")
    rows = validated_rows(read_cases(manifest),read_cases(pred),load(receipt),load(REFERENCE),
                          plan["adapter"],audit["manifest"])
    report = evaluate(rows)
    report.update(scope=plan["scope"],plan=sha(PLAN),manifest=audit["manifest"],audit=sha(root/"data/audit.json"),
                  program=sha(Path(__file__)),reference=REF_SHA,adapter=plan["adapter"],
                  run=dict(receipt=sha(receipt),predictions=sha(pred),n=len(rows)))
    archive(root/"scores",{"study.json":encode(report),"study.jsonl":lines(rows)},replay)
    for v,counts in report["by_view"].items():
        print(v,{k:counts[k] for k in METRICS})
    print("Correct in every view",report["stable"]["all"]["correct_in_every_view"])
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    score(args.root,args.replay)
