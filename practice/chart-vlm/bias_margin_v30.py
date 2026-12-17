"""Post hoc tick-multiple counts. These diagnostics cannot select a model."""
import argparse
from pathlib import Path

from fit_margin_v30 import fit
from paired_margin_v30 import paired
from contrast_margin_v30 import contrast
from transfer_layout_v19 import archive, check, encode, read_cases, sha


def multiple(value, step):
    return type(value) is int and value>0 and value%step==0


def regime(gold, step):
    return "sub" if gold<step else "one" if gold==step else "multi"


def frequencies(values):
    # Keep invalid and zero predictions in the denominator. Distinguish exact
    # answers from a positive multiple that contradicts a non-multiple gold.
    result = dict(n=len(values),gold_multiple=0,one_tick_reference=0,models={})
    for q in values:
        g,s = q["expected"],q["tick_step"]
        check(type(g) is int and g>0 and s in (10,20),"bad difference")
        result["gold_multiple"] += int(multiple(g,s))
        result["one_tick_reference"] += int(g==s)
        for arm,item in q["outputs"].items():
            r = result["models"].setdefault(arm,dict(multiple=0,one_tick=0,off_grid_to_multiple=0,
                                                     correct=0,zero=0,invalid=0))
            a = item["formatted"]
            v = a["observed"]
            r["correct"] += int(a["status"]=="correct")
            if type(v) is not int or v<0 or a["unit_correct"] is not True:
                r["invalid"] += 1
                continue
            r["zero"] += int(v==0)
            r["one_tick"] += int(v==s)
            r["multiple"] += int(multiple(v,s))
            r["off_grid_to_multiple"] += int(not multiple(g,s) and multiple(v,s))
    return result


def panel(rows):
    check(len(rows)==48,"48 differences required")
    def groups(part):
        return {k:frequencies([q for q in part if k=="all" or regime(q["expected"],q["tick_step"])==k])
                for k in ("all","sub","one","multi")}
    return dict(groups(rows),by_step={str(s):groups([q for q in rows if q["tick_step"]==s])
                                     for s in (10,20)})


def review(root,replay):
    report = dict(scope="Post hoc only. Counts are per question, not independent trials. "
                  "Multiples require a positive integer and correct unit. "
                  "One-tick reference always predicts tick_step in the correct unit.",
                  script=sha(Path(__file__)),sources={},panels={})
    for name,verify in (("fit",fit),("paired",paired),("contrast",contrast)):
        verify(root,True)
        source = root/"scores"/(name+".jsonl")
        cases = read_cases(source)
        report["sources"][name] = sha(source)
        for label in ((False,) if name=="fit" else (False,True)):
            rows = [q for q in cases.values() if q["task"]=="difference" and q["value_labels"] is label]
            report["panels"][name+("-labels" if label else "-axis")] = panel(rows)
    archive(root/"scores",{"bias.json":encode(report)},replay)
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    for name,result in review(args.root,args.replay)["panels"].items():
        print(name,result["all"]["gold_multiple"],result["all"]["models"]["margin"])
