"""Known-renderer diagnostic. Recognize PNG bytes and a question, then attach reference metadata."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re

from pixels_margin_v30 import SIZE, PLOT, XS, scan, y_at
from transfer_layout_v19 import P, archive, check, encode, lines, load, read, sha

FONT = "d79c55e68b1131eea0cc1c47be4f572d964f28c682e143db2ad09c1e4cb07a3f"
X_BOX = (96,402,752,440)
Y_BOX = (0,110,94,402)


def unique(options,what):
    check(len(options)==1,"ambiguous or unsupported "+what)
    return options[0]


def read_number(y,limit):
    # Exhaust the entire axis, not just values near a tick or the expected half-step.
    return unique([v for v in range(1,limit) if y_at(v,limit)==y],"integer height")


def operands(question,labels,unit,values):
    ask = re.fullmatch(r"请算出「([^」]+)」比「([^」]+)」多出的数量，单位为([^。]+)。",question)
    check(ask and ask[3]==unit and ask[1]!=ask[2],"unexpected question")
    indices = [unique([j for j,l in enumerate(labels) if l==k],"category") for k in ask.group(1,2)]
    nums = [values[i] for i in indices]
    return dict(indices=indices,operands=nums,answer=nums[0]-nums[1],unit=unit)


@lru_cache(maxsize=8)
def templates(font,bins):
    from PIL import Image, ImageDraw
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import get_font, TEXT
    size,plot,bg,_ = GEOMETRY["train"]
    check((size,plot)==(SIZE,PLOT),"unexpected layout")
    xs,ys = [],[]
    for kind,sources in SOURCES["train"].items():
        for src in sources:
            canvas = Image.new("RGB",SIZE,bg)
            draw = ImageDraw.Draw(canvas)
            for x,label in zip(XS,src.labels,strict=True):
                draw.text((x,PLOT[3]+27),label,font=get_font(font,21),fill=TEXT,anchor="mm")
            xs.append((canvas.crop(X_BOX).tobytes(),kind,src))
    for step in (10,20):
        canvas = Image.new("RGB",SIZE,bg)
        draw = ImageDraw.Draw(canvas)
        for i in range(bins+1):
            y = y_at(i*step,bins*step)
            draw.text((PLOT[0]-12,y),str(i*step),font=get_font(font,17),fill=TEXT,anchor="rm")
        ys.append((canvas.crop(Y_BOX).tobytes(),step))
    return xs,ys


def extract(png,question,font):
    """No case identifier, file path, reference answer, split or annotation enters this function."""
    from PIL import Image, ImageColor
    from build_difference_v3 import GEOMETRY
    from build_release_data import Layout, render
    _,_,bg,palette = GEOMETRY["train"]
    with Image.open(BytesIO(png)) as img:
        check(img.size==SIZE and img.mode=="RGB" and img.format=="PNG","unexpected source image")
        # The left margin of the plotting area precedes every bar and line segment.
        grid = [y for y in range(PLOT[1],PLOT[3]) if img.getpixel((105,y))==(195,204,209)]
        bins = len(grid)
        check(1<=bins<=32,"unreadable grid")
        xs,ys = templates(font,bins)
        xraw,yraw = img.crop(X_BOX).tobytes(),img.crop(Y_BOX).tobytes()
        kind,source = unique([(k,s) for crop,k,s in xs if crop==xraw],"x labels")
        step = unique([v for crop,v in ys if crop==yraw],"tick labels")
        limit = bins*step
        check(grid==[y_at(j*step,limit) for j in range(bins,0,-1)],"grid spacing")
        columns = [[img.getpixel((x,y)) for y in range(SIZE[1])] for x in XS]
        candidates = []
        for color in palette:
            for shape in ("bar","line"):
                try:
                    marks = [scan(c,shape,ImageColor.getrgb(color),ImageColor.getrgb(bg)) for c in columns]
                except ValueError:
                    continue
                candidates.append((shape,color,marks))
        shape,color,marks = unique(candidates,"foreground")
        check(shape==kind,"shape and category template disagree")
        values = [read_number(y,limit) for y in marks]
        # Require an exact RGB round trip, including the absence of annotations.
        stream = BytesIO()
        render(stream,shape,source,Layout("pixel",SIZE,PLOT,step,limit,False,False,bg),values,color,font)
        with Image.open(BytesIO(stream.getvalue())) as rebuilt:
            check(rebuilt.tobytes()==img.tobytes(),"unexpected source pixels")
        return dict(status="ok",chart_type=shape,color=color,labels=list(source.labels),
                    tick_step=step,top_tick=limit,grid=grid,centers=marks,values=values,
                    x_sha256=sha256(xraw).hexdigest(),y_sha256=sha256(yraw).hexdigest(),
                    rgb_sha256=sha256(img.tobytes()).hexdigest(),
                    **operands(question,source.labels,source.unit,values))


def recognize(png,question,font):
    try:
        return extract(png,question,font)
    except (ValueError,OSError) as exc:
        return dict(status="decline",reason=str(exc))


def annotate(png,values,centers,font):
    """Only the five independently decoded values are drawn. No difference or target cue."""
    from PIL import Image, ImageDraw
    from build_difference_v3 import GEOMETRY
    from build_release_data import get_font, TEXT
    _,_,bg,_ = GEOMETRY["train"]
    stream = BytesIO()
    with Image.open(BytesIO(png)) as img:
        draw = ImageDraw.Draw(img)
        for x,y,n in zip(XS,centers,values,strict=True):
            draw.text((x,y-15),str(n),font=get_font(font,17),fill=TEXT,stroke_width=2,stroke_fill=bg,anchor="mm")
        img.save(stream,format="PNG")
    return stream.getvalue()


def measure(root,font):
    check(sha(font)==FONT and not (root/"pixel").exists(),"font or reused output")
    records,views = [],{}
    for file in ("manifest.jsonl","probe.jsonl"):
        for q in read(root/"data"/file):
            png = (root/"data"/q["image_path"]).read_bytes()
            result = recognize(png,q["question"],font)
            if file=="probe.jsonl" and result["status"]=="ok":
                labeled = annotate(png,result["values"],result["centers"],font)
                result["label_sha256"] = sha256(labeled).hexdigest()
                views[q["case_id"]] = labeled
            records.append(dict(case_id=q["case_id"],split=q["split"],image_sha256=sha256(png).hexdigest(),
                                question=q["question"],**result))
    return records,views


def validate(q,r):
    check(all(q[k]==r[k] for k in ("case_id","split","image_sha256","question")),"wrong input association")
    if r["status"]=="decline":
        check(bool(r["reason"]) and "answer" not in r,"decline must not guess")
        return
    check(r["status"]=="ok" and len(r["centers"])==len(r["values"])==len(r["labels"])==5
          and r["tick_step"] in (10,20) and r["top_tick"]==r["tick_step"]*len(r["grid"]),
          "incomplete decoding")
    check(r["grid"]==[y_at(j*r["tick_step"],r["top_tick"]) for j in range(len(r["grid"]),0,-1)]
          and [read_number(y,r["top_tick"]) for y in r["centers"]]==r["values"],"height drift")
    check(all(r[k]==v for k,v in operands(r["question"],r["labels"],r["unit"],r["values"]).items()),
          "changed reported subtraction")
    for k in ("rgb_sha256","x_sha256","y_sha256"):
        check(re.fullmatch("[a-f0-9]{64}",r[k]),"invalid digest")


def run(root,font=None,images=False):
    folder = root/"pixel"
    if font:
        records,views = measure(root,font)
    else:
        records = read(folder/"reads.jsonl")
    paths = [root/"data"/name for name in ("manifest.jsonl","probe.jsonl")]
    training,probe = map(read,paths)
    check(len(training)==len(probe)==48 and len(records)==len({r["case_id"] for r in records})==96,
          "incomplete source panel")
    # Only now, after all predictions are frozen, compare against the reference metadata.
    scores = {}
    for panel,part in ((training,records[:48]),(probe,records[48:])):
        stats = Counter()
        for q,r in zip(panel,part,strict=True):
            validate(q,r)
            if images:
                check(sha(root/"data"/q["image_path"])==r["image_sha256"],"source image drift")
            stats["n"] += 1
            if r["status"]=="ok":
                stats["accepted"] += 1
                stats["all_values"] += r["values"]==q["values"]
                stats["operands"] += r["operands"]==q["operands"]
                stats["correct"] += r["answer"]==q["expected"] and r["unit"]==q["unit"]
        scores[panel[0]["split"]] = dict(stats)
    annotated = []
    files = {"reads.jsonl":lines(records)}
    if all(r["status"]=="ok" for r in records[48:]):
        for n,(q,r) in enumerate(zip(probe,records[48:],strict=True),1):
            path = f"images/annotated-{n:02d}.png"
            digest = r["label_sha256"]
            check(re.fullmatch("[a-f0-9]{64}",digest) and digest!=r["image_sha256"],"missing annotation")
            if font:
                files["data/"+path] = views[q["case_id"]]
            elif images:
                check(sha(folder/"data"/path)==digest,"annotation drift")
            annotated.append(dict(q,image_path=path,image_sha256=digest,value_labels=True))
        files["data/manifest.jsonl"] = lines(annotated)
    meta = dict(scope="Known renderer and font, original PNG bytes and question only. No model evaluation.",
                sources={p.name:sha(p) for p in paths},font=FONT,scores=scores,
                scripts={k:sha(P/(k+".py")) for k in ("pixel_half_v32","pixels_margin_v30",
                         "build_difference_v3","build_release_data")},
                reads=sha256(files["reads.jsonl"]).hexdigest(),
                manifest=sha256(files["data/manifest.jsonl"]).hexdigest() if annotated else None,
                declined=[r["case_id"] for r in records if r["status"]=="decline"])
    files["audit.json"] = encode(meta)
    archive(folder,files,font is None)
    return annotated,records,meta


def verify(root,images=False):
    return run(root,images=images)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--font",type=Path)
    mode.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    _,_,meta = run(args.root,font=args.font)
    print(meta["scores"],"declines",len(meta["declined"]),meta["manifest"])
