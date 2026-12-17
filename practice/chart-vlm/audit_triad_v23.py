"""v23 paired diagnostics. A consistent sum is not sufficient for exact chart answers."""
import argparse
from itertools import combinations, product
from pathlib import Path

from transfer_layout_v19 import (MANIFEST, P, REFERENCE, REF_SHA, archive, changes, check,
                                 encode, lines, load, read_cases, read_run, sha)

PREVIOUS = P/"results/2026-12-17/layer-v21"
PREVIOUS_SCORE = "6262438f107664f438af1c8d9d7e16bea12e17089b48f53ca741d512c654eb68"
VIEWS = {False:"axis", True:"labels"}
SCENES = range(1,17)
GAPS = ("hl","hm","ml")
POINTS = ("h","m","l")
ROLES = GAPS + POINTS


def group(rows, models):
    """Validate the two views and all independent prompts before joining by role."""
    cells = {(q["scene"],q["value_labels"],q["role"]):q for q in rows}
    check(len(rows)==len({q["case_id"] for q in rows})==192 and
          set(cells)==set(product(SCENES,VIEWS,ROLES)), "expected a complete unique triad grid")
    check(len({q["image_sha256"] for q in rows})==len({q["image_id"] for q in rows})==32,
          "image coverage")
    charts = {}
    for scene, flag in product(SCENES,VIEWS):
        chart = charts[scene,flag] = {role:cells[scene,flag,role] for role in ROLES}
        first = chart["hl"]
        points = [chart[k]["expected"] for k in POINTS]
        check(points==first["triplet"] and points[0]>points[1]>points[2], "invalid high/middle/low")
        for role, q in chart.items():
            check(type(q["value_labels"]) is bool and type(q["scene"]) is int and
                  set(q["outputs"])==set(models), "view or model mismatch")
            check(all(q[k]==first[k] for k in ("image_id","image_sha256","triplet","unit","values")),
                  "mismatched image")
            check(all(q[k]==cells[scene,False,role][k] for k in ("question","values","unit","expected")),
                  "paired views changed question or truth")
            check(q["task"]==("read" if role in POINTS else "difference") and
                  type(q["expected"]) is int, "wrong role")
            if role in GAPS:
                operands = [chart[k]["expected"] for k in role]
                check(operands==q["operands"]==[q["values"][i] for i in q["indices"]] and
                      q["expected"]==operands[0]-operands[1] and
                      q["operand_labels"]==[chart[k]["read_label"] for k in role], "wrong endpoints")
    return charts


def answer(chart, model):
    data = {k:q["outputs"][model]["formatted"] for k,q in chart.items()}
    correct = {k:s["status"]=="correct" for k,s in data.items()}
    eligible = {k:type(s["observed"]) is int and s["unit_correct"] for k,s in data.items()}
    for k,s in data.items():
        check(correct[k] == (eligible[k] and s["observed"]==chart[k]["expected"]),
              "formatted flag mismatch")
    both = [k for k in GAPS if all(correct[x] for x in k)]
    wrong = [k for k in both if not correct[k]]
    residual = None
    if all(eligible[k] for k in GAPS):
        residual = data["hm"]["observed"] + data["ml"]["observed"] - data["hl"]["observed"]
    exact = all(correct[k] for k in GAPS)
    check(not exact or residual==0, "correct gaps must add up")
    return dict(values={k:s["observed"] for k,s in data.items()},correct=correct,
                invalid=[k for k,s in data.items() if s["status"].startswith("invalid_")],
                wrong_unit=[k for k,s in data.items() if s["status"]=="wrong_unit"],
                both_reads=both,wrong_despite_reads=wrong,triad_correct=exact,
                all_reads=all(correct[k] for k in POINTS),residual=residual)


def counts(charts, model):
    images = [q[model] for q in charts]
    def ids(field):
        return [q["ids"][role] for q in charts for role in q[model][field]]
    def hits(roles):
        return sum(q["correct"][r] for q in images for r in roles)
    return dict(direct_correct=hits(GAPS), read_correct=hits(POINTS),
                both_reads=len(ids("both_reads")), wrong_despite_reads=ids("wrong_despite_reads"),
                triad_correct=sum(d["triad_correct"] for d in images),
                all_reads=sum(d["all_reads"] for d in images),
                all_six=sum(d["triad_correct"] and d["all_reads"] for d in images),
                consistent_wrong=sum(d["residual"]==0 and not d["triad_correct"] for d in images),
                inconsistent=sum(d["residual"] not in (None,0) for d in images),
                unusable_triads=sum(d["residual"] is None for d in images),
                invalid=ids("invalid"),wrong_unit=ids("wrong_unit"))


def compare(charts, before, after):
    def flags(name, roles):
        return {q["ids"][k]:q[name]["correct"][k] for q in charts for k in roles}
    def triads(name):
        return {q["scene"]:q[name]["triad_correct"] for q in charts}
    def delta(q, roles):
        return sum(q[after]["correct"][k]-q[before]["correct"][k] for k in roles)
    return dict(direct=changes(flags(before,GAPS),flags(after,GAPS)),
                read=changes(flags(before,POINTS),flags(after,POINTS)),
                triad=changes(triads(before),triads(after)),
                by_scene={str(q["scene"]):dict(direct=delta(q,GAPS),read=delta(q,POINTS)) for q in charts})


def summarize(rows):
    """Accept scored transfer JSONL (base, triad) or the four-arm diagnostic rows."""
    check(bool(rows), "missing rows")
    models = tuple(rows[0]["outputs"])
    check(len(models)>=2, "need a comparison")
    grid = group(rows,models)
    groups, comparisons, scenes = {}, {}, {}
    for flag,view in VIEWS.items():
        charts = []
        for scene in SCENES:
            chart = grid[scene,flag]
            item = dict(scene=scene,ids={k:q["case_id"] for k,q in chart.items()},
                        expected={k:q["expected"] for k,q in chart.items()})
            item.update({name:answer(chart,name) for name in models})
            charts.append(item)
        groups[view] = {name:counts(charts,name) for name in models}
        comparisons[view] = {a+"_to_"+b:compare(charts,a,b) for a,b in combinations(models,2)}
        scenes[view] = charts
    return dict(groups=groups,comparisons=comparisons,scenes=scenes)


def audit(root,replay):
    from train_triad_v23 import development

    dev = development(root,True)
    adapters = dev["adapters"]
    check(dev["candidate"]=="triad", "unregistered candidate")
    path = PREVIOUS/"scores/transfer.json"
    check(sha(path)==PREVIOUS_SCORE and sha(REFERENCE)==REF_SHA, "prior results drift")
    known = load(path)
    check(known["candidate"]=="late" and known["adapter"]==adapters["parent"], "unexpected parent")
    check(len({adapters[a]["adapter_model.safetensors"] for a in ("parent","cross","triad")})==3,
          "identical weights")
    manifest = PREVIOUS/"transfer/data"/MANIFEST
    cases = read_cases(manifest)
    runs, scores = {}, {}
    for model in ("base","parent","cross","triad"):
        original = {"base":"base","parent":"late"}.get(model)
        folder = PREVIOUS/"transfer"/original if original else root/"post"/model
        expected = None if model=="base" else adapters[model]
        scores[model], sizes, runs[model] = read_run(folder,cases,load(REFERENCE),expected,manifest)
        if original:
            check(runs[model]==known["runs"][original], "archived run mismatch")
        if model=="base":
            reference = sizes
        check(reference==sizes, "prompt lengths changed")
    rows = [dict(q,outputs={model:table[k] for model,table in scores.items()}) for k,q in cases.items()]
    old = [dict(q,outputs=dict(base=q["outputs"]["base"],late=q["outputs"]["parent"])) for q in rows]
    archive(PREVIOUS/"scores",{"transfer.jsonl":lines(old)},True)
    result = dict(scope="Seen v21 scenes only. No model selection or release. Formatted strict by view. "
                        "48 direct and 48 point questions per view. 16 triads per view. "
                        "Residual is hm + ml - hl. It requires all three direct integers with correct units.",
                  source=PREVIOUS_SCORE,script=sha(Path(__file__)),manifest=sha(manifest),
                  dev=sha(root/"scores/dev.json"),runs=runs,**summarize(rows))
    archive(root/"scores",{"seen.json":encode(result),"seen.jsonl":lines(rows)},replay)
    for view, panel in result["groups"].items():
        for model,x in panel.items():
            print(view,model,"direct",x["direct_correct"],"read",x["read_correct"],
                  "triad",x["triad_correct"],"wrong despite reads",len(x["wrong_despite_reads"]),
                  "of",x["both_reads"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    audit(args.root,args.replay)
