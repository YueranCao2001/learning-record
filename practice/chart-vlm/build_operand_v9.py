"""Matched chart, chart-with-values, identical text, and explicit arithmetic controls."""
import argparse
from pathlib import Path

from build_halfstep_v8 import check_overlap, past
from build_offset import encode
from build_transfer_v6 import DAY, P, check, design as templates, lines, read, sha
from score_response_v4 import load

# Zero-based template index, new low, and unrelated values. Only the high point moves.
SCENES = (
    (0,41,(23,0,0,65,34)),
    (2,57,(0,29,44,0,72)),
    (6,61,(0,32,51,18,0)),
    (8,67,(0,26,40,55,0)),
    (1,83,(0,52,117,34,0)),
    (5,107,(0,55,82,0,137)),
    (7,113,(0,49,93,0,147)),
    (10,127,(68,44,0,105,0)),
)
FILES = ("visual.jsonl","text.jsonl")


def history():
    return past()+[DAY/"panel-v8/data/combined.jsonl",DAY/"local-gaps-v8/data/manifest.jsonl"]


def prompts(high,low,unit,x,y):
    ask = f"请算出「{high}」比「{low}」多出的数量，单位为{unit}。"
    supplied = f"已知「{high}」为{x}{unit}，「{low}」为{y}{unit}。" + ask
    arithmetic = f"请计算 {x} 减去 {y} 的结果，单位为{unit}。"
    return ask,supplied,arithmetic


def design():
    original,points = templates()
    direct,probes,given,text = [],[],[],[]
    for i,(which,low,other) in enumerate(SCENES,1):
        ref = original[2*which]
        hi,lo = ref["indices"]
        step = ref["tick_step"]
        check(other[hi]==other[lo]==0,"invalid positions")
        for offset,tag in ((-1,"m"),(0,"c"),(1,"p")):
            series = f"values-v9-{i:02d}-{tag}"
            gap = step//2+offset
            high = low+gap
            values = list(other)
            values[hi],values[lo] = high,low
            check(len(set(values))==5 and min(values)>0 and max(values)<8*step,"invalid values")
            unit = ref["unit"]
            ask,supplied,calculation = prompts(*ref["operand_labels"],unit,high,low)
            for suffix,condition,question in (("text","given_text",supplied),("calc","arithmetic",calculation)):
                text.append(dict(case_id=series+"-"+suffix, series_id=series, condition=condition,
                                 question=question, expected=gap, unit=unit))
            for j,suffix in enumerate(("a","b")):
                index = 2*which+j
                key = series+"-"+suffix
                same = dict(series_id=series,offset=offset,image_path="images/"+key+".png",gap_kind="short")
                row = {**original[index],**same,"case_id":key,"pair_id":series,"question":ask,
                       "values":values,"expected":gap,"operands":[high,low],"condition":"direct"}
                direct.append(row)
                for n,(role,value) in enumerate((("high",high),("low",low))):
                    probes.append({**points[2*index+n],**same,"case_id":key+"-"+role,"expected":value,
                                   "pair_id":series+"-"+role,"condition":role})
                given.append({**row,"question":supplied,"case_id":key+"-given","pair_id":series+"-given",
                              "condition":"given_image"})
    return direct+probes+given,text


def metadata(folder):
    return dict(scope="Diagnostic only. Values supplied to the model never contribute to release checks.",
                design=sha(Path(__file__)),templates=sha(P/"build_transfer_v6.py"),
                renderer=sha(P/"build_release_data.py"),catalog=sha(P/"build_difference_v3.py"),
                history={f.relative_to(P).as_posix():sha(f) for f in history()},
                files={f:sha(folder/f) for f in FILES})


def verify(folder):
    visual,text = design()
    actual = read(folder/FILES[0])
    hashes = {r["image_path"]:r["image_sha256"] for r in actual}
    check(len(set(hashes.values()))==len(hashes)==48 and len(visual)==192 and len(text)==48,"panel count")
    for row in visual:
        row["image_sha256"] = hashes[row["image_path"]]
        if (folder/"images").exists():
            check(sha(folder/row["image_path"])==row["image_sha256"],"pixels changed")
    for name,rows in zip(FILES,(visual,text),strict=True):
        check(len({r["case_id"] for r in rows})==len(rows),"duplicate id")
        check((folder/name).read_bytes()==lines(rows),"case changed")
    check(len({r["question"] for r in text})==48,"duplicate text")
    prior = {tuple(r["operands"]) for f in history() for r in read(f) if isinstance(r.get("operands"),list)}
    pairs = {tuple(r["operands"]) for r in visual[:48]}
    check(len(pairs)==24 and not pairs.intersection(prior),"old operand pair")
    check_overlap(visual[:48],history())
    audit = load(folder/"audit.json")
    check(all(audit[k]==v for k,v in metadata(folder).items()),"audit drift")
    return audit


def generate(folder,font):
    import PIL
    from build_difference_v3 import GEOMETRY,SOURCES
    from build_release_data import Layout,render
    size,plot,bg,palette = GEOMETRY["train"]
    sources = {src.group:src for pool in SOURCES["train"].values() for src in pool}
    visual,text = design()
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for r in visual[:48]:
        src = sources[r["source_group"]]
        check([src.labels[k] for k in r["indices"]]==r["operand_labels"] and r["unit"]==src.unit
              and r["color"] in palette,"renderer mismatch")
        step = r["tick_step"]
        layout = Layout(r["template_family"],size,plot,step,8*step,r["value_labels"],step==20,bg)
        render(folder/r["image_path"],r["chart_type"],src,layout,r["values"],r["color"],font)
    for r in visual:
        r["image_sha256"] = sha(folder/r["image_path"])
    for f,rows in zip(FILES,(visual,text),strict=True):
        (folder/f).write_bytes(lines(rows))
    (folder/"audit.json").write_bytes(encode(dict(**metadata(folder),pillow=PIL.__version__,font=sha(font))))
    return verify(folder)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--font",type=Path)
    args = parser.parse_args()
    if args.font:
        check(not args.root.exists(),"use an empty output path")
        check(generate(args.root/"data",args.font)==generate(args.root/"rebuild",args.font),"render drift")
    print(verify(args.root/"data")["files"])
