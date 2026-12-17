"""Answer a fixed-renderer integer chart only if the requested gap is identifiable.

The template, source vocabulary and font are fixed. This is not general OCR.
Never infer a value from the dataset's answer distribution or the question's sign.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from pixel_half_v32 import (FONT, PLOT, SIZE, XS, X_BOX, Y_BOX, operands,
                            scan, templates, unique, y_at)
from transfer_layout_v19 import archive, check, encode, lines, load, read, sha


def possibilities(y,limit):
    candidates = [n for n in range(1,limit) if y_at(n,limit)==y]
    check(candidates,"no valid integer at this height")
    return candidates


def resolve(options,i,j,unit):
    check(i!=j and 0<=i<len(options) and 0<=j<len(options),"invalid target indices")
    check(all(s and all(type(v) is int for v in s) for s in options),"empty or invalid candidates")
    gaps = sorted({h-l for h in options[i] for l in options[j]})
    return dict(status="exact" if len(gaps)==1 else "ambiguous",
                answer=gaps[0] if len(gaps)==1 else None,unit=unit,
                possible_differences=gaps,queried=[options[i],options[j]],
                ambiguous_points=[k for k,values in enumerate(options) if len(values)>1])


def identify(png,question,font):
    from PIL import Image, ImageColor
    from build_difference_v3 import GEOMETRY
    from build_release_data import render,Layout

    check(sha(font)==FONT,"unsupported font")
    _,_,bg,palette = GEOMETRY["train"]
    with Image.open(BytesIO(png)) as im:
        check(im.size==SIZE and im.format=="PNG" and im.mode=="RGB" and not im.is_animated,"unsupported image")
        grid = [y for y in range(PLOT[1],PLOT[3]) if im.getpixel((105,y))==(195,204,209)]
        bins = len(grid)
        check(1<=bins<=32,"unsupported grid")
        xs,ys = templates(font,bins)
        x,y = im.crop(X_BOX).tobytes(),im.crop(Y_BOX).tobytes()
        kind,source = unique([(k,s) for raw,k,s in xs if raw==x],"categories")
        step = unique([s for raw,s in ys if raw==y],"ticks")
        limit = bins*step
        cols = [[im.getpixel((x,y)) for y in range(SIZE[1])] for x in XS]
        variants = []
        for color in palette:
            try:
                marks = [scan(col,kind,ImageColor.getrgb(color),ImageColor.getrgb(bg)) for col in cols]
            except ValueError:
                continue
            variants.append((color,marks))
        color,marks = unique(variants,"centers")
        options = [possibilities(y,limit) for y in marks]
        # Every representative has the same raster centre. Use one for RGB
        # verification only. The decision below uses the entire Cartesian product.
        chosen = [s[0] for s in options]
        stream = BytesIO()
        render(stream,kind,source,Layout("proof",SIZE,PLOT,step,limit,False,False,bg),chosen,color,font)
        with Image.open(stream) as check_image:
            check(im.tobytes()==check_image.tobytes(),"RGB reproduction failed")
        i,j = operands(question,source.labels,source.unit,list(range(len(options))))["indices"]
        return dict(limit=limit,marks=marks,indices=[i,j],**resolve(options,i,j,source.unit))


def answer(png,question,font):
    try:
        return identify(png,question,font)
    except (OSError, ValueError) as problem:
        return dict(status="unsupported",answer=None,reason=str(problem))


def evaluate(root,pilot,font,replay):
    from build_half_v32 import build,V31
    _,probe,_ = build(root)
    ref = V31/"data/manifest.jsonl"
    source = [q for q in read(ref) if q["role"]=="diff"]
    if not replay:
        check(sha(pilot)==sha(ref),"wrong pilot")
    folder = root/"scores"
    recorded = iter(read(folder/"interval.jsonl")) if replay else None
    records = []
    report = dict(scope="Post hoc fixed-renderer diagnostic. All unknowns count as failures. "
                        "Off-template controls must be refused. No release credit.",
                  script=sha(Path(__file__)),font=FONT,pilot=sha(ref),probe=sha(root/"data/probe.jsonl"),
                  reader=sha(Path(__file__).with_name("pixel_half_v32.py")),panels={})
    for name,cases in (("axis31",[q for q in source if not q["value_labels"]]),
                       ("labels31",[q for q in source if q["value_labels"]]),("probe32",probe)):
        check(len(cases)==48,"missing charts")
        block = dict(n=len(cases),exact=0,correct=0,ambiguous=0,unsupported=0,
                     all_unique=0,distractors_only=0,contains_gold=0)
        for q in cases:
            if replay:
                row = next(recorded)
                check(row["case_id"]==q["case_id"] and row["image_sha256"]==q["image_sha256"],"image drift")
                r = row["result"]
            else:
                src = (root/"data" if name=="probe32" else pilot.parent)/q["image_path"]
                png = src.read_bytes()
                check(sha256(png).hexdigest()==q["image_sha256"],"source image drift")
                r = answer(png,q["question"],font)
            block[r["status"]] += 1
            if r["status"]!="unsupported":
                choices = [possibilities(y,r["limit"]) for y in r["marks"]]
                check(r["indices"]==q["indices"] and r["limit"]==q["top_tick"] and
                      all(q["values"][k] in choice for k,choice in enumerate(choices)), "geometry mismatch")
                check(r==dict(limit=r["limit"],marks=r["marks"],indices=r["indices"],
                              **resolve(choices,*r["indices"],q["unit"])),"candidate drift")
                block["contains_gold"] += q["expected"] in r["possible_differences"]
                block["all_unique"] += not r["ambiguous_points"]
                block["distractors_only"] += bool(r["ambiguous_points"]) and r["status"]=="exact"
                block["correct"] += r["answer"]==q["expected"] and r["unit"]==q["unit"]
            records.append(dict(case_id=q["case_id"],image_sha256=q["image_sha256"],result=r))
        report["panels"][name] = block
    archive(folder,{"interval.json":encode(report),"interval.jsonl":lines(records)},replay)
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path)
    cli.add_argument("--font",type=Path)
    cli.add_argument("--png",type=Path)
    cli.add_argument("--question")
    cli.add_argument("--pilot",type=Path)
    cli.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    if args.png and args.question and args.font and not (args.replay or args.root or args.pilot):
        print(json.dumps(answer(args.png.read_bytes(),args.question,args.font),ensure_ascii=False))
    elif args.root and not (args.png or args.question) and (
        (args.replay and not (args.pilot or args.font)) or (not args.replay and args.pilot and args.font)):
        print(evaluate(args.root,args.pilot,args.font,args.replay)["panels"])
    else:
        cli.error("use --png --question --font, --root --pilot --font or --root --replay")
