"""Post hoc v33 matches by chart type, tick step and true answer. No new inference."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import median

import score_borrow_v33 as primary
from pixels_margin_v30 import y_at
from transfer_layout_v19 import P, archive, check, encode, lines, load, read_cases, sha


PLAN = P/"borrow-plan-v33.json"
PLAN_PIN = "b64ef19b40def81cd781d5bd4c494463d6b187252a7dfe38d5ecd6ea78b8c3ca"
SCORE_PIN = "6e400b6ab4044dc3bac93777a36c4faa2bfe4b71e63e87a4a748db5a145f92ce"
OUTCOMES = {(True,True):"both_correct", (True,False):"no_borrow_only",
            (False,True):"borrow_only", (False,False):"both_wrong"}
ARMS = primary.ARMS


def validate(rows):
    check(rows and all(len({q[k] for q in rows})==len(rows) for k in ("case_id","image_sha256")),
          "missing or duplicate diagnostic cases")
    for q in rows:
        check(q["cell"]==primary.cell(q) and q["panel"] in primary.PANELS and
              q["split"]==primary.PANELS[q["panel"]][1] and
              q["top_tick"]==q["tick_step"]*q["bins"] and set(q["outputs"])==set(ARMS),
              "diagnostic metadata drift")
        check(q["strict"]=={m:primary.evaluate(q,m) for m in ARMS},"strict score drift")


def member(q):
    info = {k:q[k] for k in ("case_id","scene","source_group","unit","question","operands",
                             "indices","borrow_columns","image_sha256","strict")}
    a,b = q["operands"]
    return dict(info, widths=[len(str(a)),len(str(b))], crosses_hundred=a//100!=b//100,
                gap_pixels=y_at(b,q["top_tick"])-y_at(a,q["top_tick"]),
                answer_on_chart=q["expected"] in q["values"])


def match(rows):
    """Match before looking at performance. A duplicate or missing side is an error."""
    validate(rows)
    index = {}
    for q in rows:
        key = (q["panel"],q["chart_type"],q["tick_step"],q["expected"])
        sides = index.setdefault(key,{})
        check(q["borrow"] not in sides,"duplicate match side")
        sides[q["borrow"]] = q
    pairs = []
    for (panel,kind,step,value),sides in sorted(index.items()):
        check(set(sides)=={False,True},"missing match side")
        left,right = member(sides[False]),member(sides[True])
        classes = {m:OUTCOMES[left["strict"][m]["correct"],right["strict"][m]["correct"]] for m in ARMS}
        pairs.append(dict(pair_id=f"{panel}-{kind}-{step:02d}-{value:02d}",panel=panel,chart_type=kind,
                          tick_step=step,expected=value,digits=len(str(value)),same_width=left["widths"]==right["widths"],
                          same_source=left["source_group"]==right["source_group"],same_unit=left["unit"]==right["unit"],
                          same_question=left["question"]==right["question"],no_borrow=left,borrow=right,models=classes))
    return pairs


def counts(pairs):
    models = {}
    for m in ARMS:
        values = Counter(p["models"][m] for p in pairs)
        d = {name:values[name] for name in OUTCOMES.values()}
        d.update(no_borrow_correct=d["both_correct"]+d["no_borrow_only"],
                 borrow_correct=d["both_correct"]+d["borrow_only"],
                 borrow_minus_no_borrow=d["borrow_only"]-d["no_borrow_only"])
        models[m] = d
    flags = {}
    for key in ("no_borrow","borrow","both_correct"):
        flags[key] = {m:{p["pair_id"]:(p["models"][m]=="both_correct" if key=="both_correct"
                                       else p[key]["strict"][m]["correct"]) for p in pairs} for m in ARMS}
    return dict(n=len(pairs),same_source=sum(p["same_source"] for p in pairs),
                same_unit=sum(p["same_unit"] for p in pairs),same_question=sum(p["same_question"] for p in pairs),
                models=models,comparisons={k:primary.compare(v) for k,v in flags.items()})


def contrast(pairs):
    result = {}
    for name,subset in (("all",pairs), ("same_width",[p for p in pairs if p["same_width"]])):
        result[name] = counts(subset)
        result[name]["digits"] = {str(d):counts([p for p in subset if p["digits"]==d]) for d in (1,2)}
    return result


def distribution(part, training):
    """References are training ground truths, not model outputs or prior checkpoints."""
    numbers = [q["expected"] for q in part]
    xs = [member(q) for q in part]
    gaps = [x["gap_pixels"] for x in xs]
    widths = Counter("x".join(map(str,x["widths"])) for x in xs)
    return dict(n=len(part),distinct_answers=sorted(set(numbers)),
                seen_as_train_answer=sum(n in training["answer"] for n in numbers),
                seen_as_train_operand=sum(n in training["operand"] for n in numbers),
                seen_as_train_label=sum(n in training["label"] for n in numbers),
                crossing_hundreds=sum(x["crosses_hundred"] for x in xs),
                chained_borrow=sum(len(x["borrow_columns"])>1 for x in xs),
                operand_widths=dict(sorted(widths.items())), high_on_right=sum(q["indices"][0]>q["indices"][1] for q in part),
                gap_pixels=dict(min=min(gaps,default=None), max=max(gaps,default=None),
                                median=median(gaps) if gaps else None, at_most_five=sum(v<=5 for v in gaps)),
                answer_on_chart_ids=sorted(x["case_id"] for x in xs if x["answer_on_chart"]))


def appendix(train, probe):
    training = dict(answer={q["expected"] for q in train},
                    operand={n for q in train for n in q["operands"]},
                    label={n for q in train for n in q["values"]})
    def inventory(part):
        return dict(image={q["image_sha256"] for q in part},question={q["question"] for q in part},
                    target={tuple(q["operands"]) for q in part},
                    visible={p for q in part for p in combinations(sorted(q["values"]),2)})
    a,b = inventory(train),inventory(probe)
    overlap = {k:len(a[k]&b[k]) for k in a}
    check(not any(overlap.values()),"training reuse in diagnostic")
    details = {}
    for name,part in (("fit",train),("probe",probe)):
        split = lambda key,v:distribution([q for q in part if q[key]==v],training)
        axes = {}
        for step in sorted({q["tick_step"] for q in part}):
            block = [q for q in part if q["tick_step"]==step]
            check(len({(q["bins"],q["top_tick"]) for q in block})==1,"inconsistent axis limits")
            axes[str(step)] = dict(bins=block[0]["bins"],top_tick=block[0]["top_tick"],
                                   **distribution(block,training))
        details[name] = dict(all=distribution(part,training),questions=len({q["question"] for q in part}),
                             labels=sum(len(q["values"]) for q in part),axes=axes,
                             digits={str(d):split("digits",d) for d in (1,2)},
                             cells={c:split("cell",c) for c in primary.CELLS.values()})
    return dict(overlap=overlap,panels=details,
                auxiliary_characters=dict(operand_digits=sum(len(str(x)) for q in train for x in q["operands"]),
                                          answer_digits=sum(q["digits"] for q in train),operators=2*len(train)))


def audit(rows, original):
    panels,records = {},[]
    validate(rows)
    parts = {name:[q for q in rows if q["panel"]==name] for name in primary.PANELS}
    for name,part in parts.items():
        pairs = match(part)
        report = panels[name] = contrast(pairs)
        groups = original["panels"][name]["groups"]
        check(2*report["all"]["n"]==groups["all"]["n"]==len(part), "primary panel size drift")
        for (digits,borrow),cell in primary.CELLS.items():
            group = report["all"]["digits"][str(digits)]
            count = "borrow_correct" if borrow else "no_borrow_correct"
            check(group["n"]==groups[cell]["n"] and all(group["models"][m][count]==
                  groups[cell]["models"][m]["correct"] for m in ARMS),"primary stratified count drift")
        records.extend(pairs)
    return dict(panels=panels,appendix=appendix(parts["fit"],parts["probe"])),records


def paired(root,replay):
    folder = root/"scores"
    check(sha(PLAN)==PLAN_PIN and sha(P/"score_borrow_v33.py")==SCORE_PIN,"plan or primary scorer drift")
    original = primary.score(root,True)
    plan = load(PLAN)
    check(original["script"]==SCORE_PIN and original["audit"]==plan["audit"] and
          (folder/"borrow.json").read_bytes()==encode(original) and original["dev"]==sha(folder/"dev.json") and
          load(folder/"dev.json")["plan"]==PLAN_PIN and all(original["manifests"][label]==plan[name]
          for label,(name,_) in primary.PANELS.items()),"primary provenance drift")
    rows = list(read_cases(folder/"borrow.jsonl").values())
    summary,pairs = audit(rows,original)
    report = dict(scope="Post hoc diagnosis only. No selection, retry or change to the primary decision. "
                        "Pairs agree on chart type, scale and answer, not necessarily on source, wording or "
                        "operands. The width subset also matches both ordered operand digit counts.",
                  definitions="Each pair has one borrowing and one non-borrowing chart. Gaps are calculated "
                              "in source-image pixels from the renderer's y coordinates. Seen means present "
                              "in this round's training manifest. Auxiliary lengths are characters, not tokens.",
                  script=sha(Path(__file__)),plan=PLAN_PIN,primary=sha(folder/"borrow.json"),
                  rows=sha(folder/"borrow.jsonl"),dev=original["dev"],manifests=original["manifests"],**summary)
    archive(folder,{"paired.json":encode(report),"paired.jsonl":lines(pairs)},replay)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    report = paired(args.root,args.replay)
    for name in ("probe","fit"):
        for subset,group in report["panels"][name].items():
            print(name,subset,group["n"],"pairs")
            for m,counts_ in group["models"].items():
                print(m,counts_)
