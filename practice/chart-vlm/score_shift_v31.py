"""Fixed-model translation diagnostic. Endpoint subtraction never replaces a direct answer."""
import argparse
from itertools import product
from pathlib import Path

from score_offgrid_difference import guarded_subtraction
from transfer_layout_v19 import (REFERENCE, REF_SHA, archive, changes, check, encode, lines,
                                 load, read_cases, read_run, sha)


DEV_PIN = "01e35f810f0310125bf32f7f0a968ecbf2e9e779c6890ba434672233d258b345"
PLAN = Path(__file__).with_name("shift-plan-v31.json")
PLAN_PIN = "beb8648c06cfc10abe71b15f8f5ca820e23bb25658fcdc25e0b6cf413ac02e1c"
MANIFEST_PIN = "de96d7819586119a18d179fc86f7b4351bdcccc498cdfadbc7b22b5c23c61e5a"
MODELS = ("base", "parent", "margin")
SCENES = range(1,17)
POSITIONS = ("down", "center", "up")
VIEWS = {False: "axis", True: "labels"}
ROLES = ("diff", "high", "low")
BANDS = ("lower", "middle", "upper")
FLAGS = ("direct_correct", "high_correct", "low_correct", "both_reads", "manual_correct",
         "cancellation", "all_three", "wrong_despite_reads", "consistent", "consistent_wrong",
         "manual_only", "direct_only")


def models(v30):
    dev = v30/"scores/dev.json"
    check(sha(dev) == DEV_PIN and sha(REFERENCE) == REF_SHA and sha(PLAN) == PLAN_PIN and
          all(sha(v30/name) == digest for name,digest in load(PLAN)["prior"].items()), "model reference drift")
    report = load(dev)
    adapters = report["adapters"]
    check(report["candidate"] == "margin" and set(adapters) == {"parent","plain","margin"} and
          len({v["adapter_model.safetensors"] for v in adapters.values()}) == 3, "v30 adapter drift")
    return {"base": None, "parent": adapters["parent"], "margin": adapters["margin"]}


def grid(rows):
    """Reject any change beyond annotation, the two translated values and linked metadata."""
    keys = list(product(SCENES, POSITIONS, VIEWS, ROLES))
    check(len(rows) == len({q["case_id"] for q in rows}) == 288 and
          [(q["scene"],q["position"],q["value_labels"],q["role"]) for q in rows] == keys,
          "missing, duplicate or reordered shift question")
    check(all(len({q[k] for q in rows}) == 96 for k in ("image_sha256","image_path","image_id")),
          "expected 96 distinct charts")
    cells = dict(zip(keys, rows, strict=True))
    for i, pos, flag in product(SCENES, POSITIONS, VIEWS):
        center = cells[i,"center",False,"diff"]
        chart = cells[i,pos,flag,"diff"]
        step = center["tick_step"]
        check(step == (10 if i <= 8 else 20) and type(step) is int and
              center["top_tick"] == 17*step, "invalid tick step")
        if i > 8:
            template = cells[i-8,"center",False,"diff"]
            check(center["values"] == [2*v for v in template["values"]] and
                  all(center[k] == template[k] for k in ("indices","chart_type","source_group","color")),
                  "scale pairing drift")
        shift = (POSITIONS.index(pos)-1)*(step//2)
        a,b = center["indices"]
        values = center["values"].copy()
        check(len(values) == 5 and 0 <= a < 5 and 0 <= b < 5 and a != b, "invalid target indices")
        values[a] += shift
        values[b] += shift
        high,low = values[a],values[b]
        expected = dict(diff=high-low, high=high, low=low)
        check(len(set(values)) == 5 and high > low and 0 < min(values) < max(values) < center["top_tick"] and
              sorted(range(5),key=values.__getitem__) == sorted(range(5),key=center["values"].__getitem__),
              "rank or range changed")
        check(chart["indices"] == [a,b] and chart["operands"] == [high,low] and
              chart["operand_labels"] == center["operand_labels"] and
              chart["pair_id"] == cells[i,pos,False,"diff"]["pair_id"], "wrong target pair")
        for role in ROLES:
            q = cells[i,pos,flag,role]
            original = cells[i,"center",False,role]
            check(type(q["value_labels"]) is bool and type(q["scene"]) is int and
                  type(q["shift"]) is int and q["shift"] == shift and q["values"] == values and
                  q["geometry"] == (i-1)%8+1 and q["bins"] == 17 and
                  all(q[k] == center[k] for k in ("tick_step","top_tick","unit","source_group","chart_type","color"))
                  and all(q[k] == chart[k] for k in ("image_sha256","image_path","image_id","pair_id")),
                  "shift or image drift")
            check(q["question"] == original["question"] and q["task"] == ("difference" if role=="diff" else "read")
                  and type(q["expected"]) is int and q["expected"] == expected[role], "question or truth drift")
            if role != "diff":
                check(q["read_label"] == chart["operand_labels"][int(role=="low")], "wrong endpoint label")
    return cells


def answer(chart, scores):
    data = {k:scores[k]["formatted"] for k in ROLES}
    values, correct = {}, {}
    for k, value in data.items():
        unit = value["observed_unit"] == chart[k]["unit"]
        valid = type(value["observed"]) is int and unit and value["unit_correct"] is True
        values[k] = value["observed"] if valid else None
        correct[k] = value["status"] == "correct"
        check(correct[k] == (valid and values[k] == chart[k]["expected"]), "strict correctness drift")
    def bias(role):
        return None if values[role] is None else values[role] - chart[role]["expected"]
    h,l,d = bias("high"),bias("low"),bias("diff")
    delta = None if h is None or l is None else h-l
    manual,unit,refusal = guarded_subtraction(data["high"],data["low"])
    if delta is None or unit != chart["diff"]["unit"] or refusal:
        manual = None
    check((manual is None) == (delta is None) and
          (manual is None or manual-chart["diff"]["expected"] == delta), "endpoint error mismatch")
    both = correct["high"] and correct["low"]
    direct = correct["diff"]
    exact = manual == chart["diff"]["expected"]
    consistent = manual is not None and values["diff"] == manual
    return dict(values=values, correct=correct, high_error=h, low_error=l, error_delta=delta,
                direct_error=d, manual=manual, manual_correct=exact, both_reads=both,
                high_correct=correct["high"], low_correct=correct["low"], direct_correct=direct,
                cancellation=exact and not both, all_three=both and direct, wrong_despite_reads=both and not direct,
                consistent=consistent, consistent_wrong=consistent and not direct,
                manual_only=exact and not direct, direct_only=direct and not exact,
                invalid=[k for k in ROLES if values[k] is None],
                wrong_unit=[k for k in ROLES if data[k]["status"] == "wrong_unit"], scores=scores)


def records(rows, scores):
    cells = grid(rows)
    check(set(scores) == set(MODELS) and
          all(list(values) == [q["case_id"] for q in rows] for values in scores.values()), "run coverage drift")
    pairs = []
    for i,pos,flag in product(SCENES, POSITIONS, VIEWS):
        chart = {k:cells[i,pos,flag,k] for k in ROLES}
        ref = chart["diff"]
        ids = {k:q["case_id"] for k,q in chart.items()}
        band = 3*sum(ref["operands"]) // (2*ref["top_tick"])
        item = dict(ref, ids=ids, view=VIEWS[flag], height_band=BANDS[band])
        for m in MODELS:
            item[m] = answer(chart, {k:scores[m][key] for k,key in ids.items()})
        pairs.append(item)
    return pairs


def delta(a,b):
    d = changes(a,b)
    d["net"] = d["gained"] - d["lost"]
    return d


def counts(part):
    totals,raw = {},{}
    for m in MODELS:
        cells = [q[m] for q in part]
        d = {k:sum(c[k] for c in cells) for k in FLAGS}
        d.update(read_correct=d["high_correct"] + d["low_correct"],
                 invalid=sum(len(c["invalid"]) for c in cells),
                 wrong_unit=sum(len(c["wrong_unit"]) for c in cells),
                 invalid_pairs=sum(bool(c["invalid"]) for c in cells))
        for name in ("high_error","low_error","error_delta","direct_error"):
            errors = [c[name] for c in cells if c[name] is not None]
            d[name] = dict(n=len(errors), signed_sum=sum(errors), absolute_sum=sum(map(abs, errors)),
                           negative=sum(x<0 for x in errors), zero=errors.count(0), positive=sum(x>0 for x in errors))
        check(d["manual_correct"] == d["both_reads"] + d["cancellation"], "cancellation mismatch")
        totals[m] = d
        raw_hits = [{k:c["scores"][k]["raw"]["status"]=="correct" for k in ROLES} for c in cells]
        raw[m] = dict(direct_correct=sum(h["diff"] for h in raw_hits),
                      read_correct=sum(h["high"] + h["low"] for h in raw_hits),
                      both_reads=sum(h["high"] and h["low"] for h in raw_hits),
                      all_three=sum(all(h.values()) for h in raw_hits))
    paired = {}
    for metric in ("direct_correct","high_correct","low_correct","both_reads","manual_correct","all_three"):
        role = {"high_correct":"high","low_correct":"low"}.get(metric,"diff")
        paired[metric] = delta(*({q["ids"][role]:q[m][metric] for q in part} for m in ("parent","margin")))
    return dict(n=len(part), series=len({q["scene"] for q in part}), geometries=len({q["geometry"] for q in part}),
                models=totals, raw_models=raw, parent_to_margin=paired)


def stability(part):
    """A stable wrong answer and a stable correct answer are separate outcomes."""
    grid = {(q["scene"],q["position"]):q for q in part}
    check(len(grid)==len(part)==48, "incomplete shift series")
    scenes = []
    for i in SCENES:
        triplet = [grid[i,p] for p in POSITIONS]
        row = dict(scene=i, geometry=triplet[1]["geometry"], expected=triplet[1]["expected"], tick_step=triplet[1]["tick_step"],
                   ids=[q["case_id"] for q in triplet])
        for m in MODELS:
            cells = [q[m] for q in triplet]
            def constant(seq):
                return None not in seq and len(set(seq)) == 1
            direct = [c["values"]["diff"] for c in cells]
            flags = [c["direct_correct"] for c in cells]
            manual = [c["manual"] for c in cells]
            row[m] = dict(values=direct, manual=manual,
                          direct_all_correct=all(flags), direct_stable=constant(direct),
                          stable_wrong=constant(direct) and not any(flags),
                          changed_wrong=None not in direct and not constant(direct) and not any(flags),
                          correctness_flip=any(flags) and not all(flags), invalid_direct=None in direct,
                          manual_stable=constant(manual), manual_all_correct=all(c["manual_correct"] for c in cells),
                          both_track_shift=all(constant([c[k] for c in cells]) for k in ("high_error","low_error")),
                          both_reads_all=all(c["both_reads"] for c in cells),
                          all_three_all=all(c["all_three"] for c in cells))
        scenes.append(row)
    fields = [k for k,v in scenes[0]["parent"].items() if type(v) is bool]
    models = {m:{k:sum(q[m][k] for q in scenes) for k in fields} for m in MODELS}
    transitions = {k:delta(*({q["scene"]:q[m][k] for q in scenes} for m in ("parent","margin"))) for k in fields}
    return dict(n=16, geometries=8, models=models, parent_to_margin=transitions, scenes=scenes)


def summarize(pairs):
    groups, stable = {},{}
    for view in ("all",*VIEWS.values()):
        part = [q for q in pairs if view=="all" or q["view"]==view]
        d = groups[view] = {"all":counts(part)}
        for key, values in (("tick_step",(10,20)), ("position",POSITIONS), ("shift",(-10,-5,0,5,10)),
                            ("height_band",BANDS), ("geometry",range(1,9))):
            d[key] = {str(v):counts([q for q in part if q[key]==v]) for v in values}
            check(sum(x["n"] for x in d[key].values())==len(part), "stratum coverage")
        if view!="all":
            stable[view] = stability(part)
    return dict(groups=groups, stability=stable)


def score(root,replay):
    from build_shift_v31 import build, V30
    rows,meta = build(root)
    adapters = models(V30)
    path = root/"data/manifest.jsonl"
    cases = read_cases(path)
    check(rows == list(cases.values()) and lines(rows)==path.read_bytes() and
          sha(path)==meta["manifest"]==MANIFEST_PIN and meta["plan"]==PLAN_PIN and
          encode(meta)==(root/"data/audit.json").read_bytes(), "manifest changed")
    scores,runs = {},{}
    for m in MODELS:
        scores[m],layout,runs[m] = read_run(root/"runs"/m,cases,load(REFERENCE),adapters[m],path)
        if m=="base":
            reference = layout
        check(layout == reference and list(layout)==list(cases), "prompt layout drift")
    pairs = records(rows,scores)
    report = dict(scope="Shift diagnostic only. No model selection or release. Independent endpoint prompts "
                        "never replace direct answers. Eight layouts, each at two scales, give 16 linked series.",
                  definitions="Strict formatted integer and unit. Signed errors = prediction minus target. "
                              "error_delta = high_error minus low_error. Cancellation requires identical nonzero "
                              "endpoint errors. Height bands use target midpoint thirds on [0, top_tick]. "
                              "Invalid includes wrong units. Triplet order is down, center, up.",
                  script=sha(Path(__file__)), plan=PLAN_PIN, dev=DEV_PIN, reference=REF_SHA, manifest=sha(path),
                  audit=sha(root/"data/audit.json"),
                  dependencies={name:sha(Path(__file__).with_name(name)) for name in (
                      "build_shift_v31.py","score_prompt_v10.py","score_transfer_v6.py",
                      "format_chart_output.py","score_offgrid_difference.py")},
                  adapters=adapters, runs=runs, **summarize(pairs))
    archive(root/"scores", {"shift.json":encode(report),"shift.jsonl":lines(pairs)}, replay)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    report = score(args.root,args.replay)
    for view in VIEWS.values():
        for m,d in report["groups"][view]["all"]["models"].items():
            print(view, m, "direct", d["direct_correct"], "both", d["both_reads"],
                  "subtraction", d["manual_correct"], "cancellation", d["cancellation"], "all", d["all_three"])
