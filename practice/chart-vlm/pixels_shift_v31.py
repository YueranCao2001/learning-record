"""Check translations on original PNGs. Offline replay rechecks stored measurements."""
import argparse
from collections import Counter
from itertools import combinations, product
from pathlib import Path

from pixels_margin_v30 import PLOT, SIZE, XS, scan, ticks, y_at
from transfer_layout_v19 import P, archive, check, encode, load, sha

POSITIONS = ("down","center","up")
ROLES = ("diff","high","low")
PAIRS = tuple(combinations(range(3),2))


def groups(rows):
    keys = [(q["scene"],q["position"],q["value_labels"],q["role"]) for q in rows]
    check(keys==list(product(range(1,17),POSITIONS,(False,True),ROLES)),"shift panel order")
    check(len({q["case_id"] for q in rows})==288 and len({q["image_sha256"] for q in rows})==
          len({q["image_path"] for q in rows})==96,"incomplete image panel")
    result = []
    for i in range(0,288,18):
        ref = rows[i+6]
        h,l = ref["indices"]
        step,limit,base = ref["tick_step"],ref["top_tick"],ref["values"]
        check(step in (10,20) and limit==17*step and len(set(base))==len(base)==5 and
              h!=l and 0<=min(h,l)<=max(h,l)<5 and base[h]>base[l],"bad scale or indices")
        ranks = sorted(range(5),key=base.__getitem__)
        fixed = ("source_group","chart_type","color","tick_step","top_tick","unit")
        trio = []
        for j,delta in enumerate((-step//2,0,step//2)):
            values = [v+delta if k in (h,l) else v for k,v in enumerate(base)]
            check(0<min(values)<max(values)<limit and len(set(values))==5 and
                  sorted(range(5),key=values.__getitem__)==ranks,"rank or bounds drift")
            pair = []
            for flag in (0,1):
                start = i+6*j+3*flag
                diff = rows[start]
                check(diff["indices"]==[h,l] and diff["operands"]==[values[h],values[l]],"target drift")
                truth = (values[h]-values[l],values[h],values[l])
                for k,q in enumerate(rows[start:start+3]):
                    check(all(q[name]==ref[name] for name in fixed) and q["values"]==values
                          and q["shift"]==delta and q["image_path"]==diff["image_path"]
                          and q["image_sha256"]==diff["image_sha256"],"not a paired translation")
                    check(q["question"]==rows[i+k]["question"] and q["expected"]==truth[k]
                          and q["task"]==("difference" if k==0 else "read"),"prompt or answer drift")
                pair.append(diff)
            trio.append(pair)
        result.append(trio)
    return result


def delta_mask(first,second):
    from PIL import ImageChops
    r,g,b = ImageChops.difference(first,second).split()
    return ImageChops.lighter(ImageChops.lighter(r,g),b).point(lambda v:255 if v else 0)


def annotations(image,printed,points,values,face,bg,text):
    """Repaint all five text overlays and compare the complete RGB image."""
    from PIL import ImageChops, ImageDraw
    expected = image.copy()
    draw = ImageDraw.Draw(expected)
    boxes = []
    for (x,y),v in zip(points,values,strict=True):
        args = dict(font=face,anchor="mm",stroke_width=2)
        boxes.append(list(draw.textbbox((x,y-15),str(v),**args)))
        draw.text((x,y-15),str(v),fill=text,stroke_fill=bg,**args)
    check(ImageChops.difference(expected,printed).getbbox() is None,"unexpected difference beyond labels")
    mask = delta_mask(image,printed)
    changed = [mask.crop(box).histogram()[255] for box in boxes]
    check(sum(changed)==mask.histogram()[255],"overlapping or clipped annotations")
    return dict(boxes=boxes,changed=changed)


def changed_region(images,dots,i,j,indices,kind):
    from PIL import Image, ImageChops, ImageDraw
    mask = delta_mask(images[i],images[j])
    permitted = Image.new("L",SIZE)
    draw = ImageDraw.Draw(permitted)
    for k in indices:
        if kind=="bar":
            x,y = dots[i][k]
            draw.rectangle((x-32,dots[j][k][1],x+32,y-1),fill=255)
        else:
            for a in (i,j):
                x,y = dots[a][k]
                draw.line([tuple(pt) for pt in dots[a][max(0,k-1):k+2]],fill=255,width=5)
                draw.ellipse((x-7,y-7,x+7,y+7),fill=255)
    if kind=="bar":
        check(ImageChops.difference(mask,permitted).getbbox() is None,"unexpected bar change")
    else:
        check(ImageChops.subtract(mask,permitted).getbbox() is None,"unexpected line change")
    return mask.histogram()[255]


def measure(folder,trio,face,background,text):
    from PIL import Image, ImageColor
    images,dots,labels = [],[],[]
    for q,p in trio:
        with Image.open(folder/q["image_path"]) as img, Image.open(folder/p["image_path"]) as printed:
            check(all(a.size==SIZE and a.mode=="RGB" and a.format=="PNG" for a in (img,printed)),
                  "unexpected image geometry")
            colour = ImageColor.getrgb(q["color"])
            points = [[x,scan([img.getpixel((x,y)) for y in range(SIZE[1])],q["chart_type"],colour,
                              ImageColor.getrgb(background))] for x in XS]
            labels.append(annotations(img,printed,points,q["values"],face,background,text))
            images.append(img.copy())
            dots.append(points)
    ref = trio[0][0]
    changes = [changed_region(images,dots,i,j,ref["indices"],ref["chart_type"]) for i,j in PAIRS]
    return dict(centers=dots,labels=labels,changed=changes)


def scene(trio,measurements):
    ref = trio[1][0]
    limit = ref["top_tick"]
    h,l = ref["indices"]
    dots = measurements["centers"]
    gaps = []
    for pair,points,labels in zip(trio,dots,measurements["labels"],strict=True):
        expected = [[x,y_at(v,limit)] for x,v in zip(XS,pair[0]["values"],strict=True)]
        check(points==expected,"bar top or marker centre mismatch")
        gaps.append(points[l][1]-points[h][1])
        last = -1
        for (x,y),box,n in zip(points,labels["boxes"],labels["changed"],strict=True):
            x1,y1,x2,y2 = box
            check(last<=x1<=x<x2<=SIZE[0] and 0<=y1<=y-15<y2<=SIZE[1] and 0<n<=(x2-x1)*(y2-y1),
                  "invisible or clipped annotation")
            last = x2
    scale = (PLOT[3]-PLOT[1])/limit
    movement = []
    for (i,j),n in zip(PAIRS,measurements["changed"],strict=True):
        delta = (trio[j][0]["shift"]-trio[i][0]["shift"])*scale
        steps = [dots[i][k][1]-dots[j][k][1] for k in (h,l)]
        errors = [round(a-delta,8) for a in steps]
        check(0<n<=SIZE[0]*SIZE[1] and steps==[delta,delta] and delta==8*(j-i),
              "incorrect two-point shift")
        check(gaps[j]-gaps[i]==steps[0]-steps[1],"gap drift")
        if ref["chart_type"]=="bar":
            check(n==65*sum(steps),"unexpected bar area")
        movement.append(dict(pair=[POSITIONS[i],POSITIONS[j]],pixels=steps,ideal=round(delta,8),errors=errors))
    return dict(scene=ref["scene"],kind=ref["chart_type"],images=[q["image_sha256"] for pair in trio for q in pair],
                measurement=measurements,movements=movement,gaps=gaps,gap_range=max(gaps)-min(gaps))


def scale_pair(first,second):
    check(first["scene"]+8==second["scene"] and first["value_labels"] is second["value_labels"] is False
          and all(first[k]==second[k] for k in ("indices","position","color","chart_type","source_group",
                                                  "unit","question"))
          and all(2*first[k]==second[k] for k in ("tick_step","top_tick","expected","shift"))
          and [v*2 for v in first["values"]]==second["values"],"not a scale pair")


def tick_reference(face,bg,text):
    """Build the exact expected RGB difference for the tick legends, including antialiasing."""
    from PIL import Image, ImageChops, ImageDraw
    samples = []
    for step in (10,20):
        canvas = Image.new("RGB",SIZE,bg)
        draw = ImageDraw.Draw(canvas)
        for j in range(18):
            draw.text((PLOT[0]-12,y_at(j*step,17*step)),str(j*step),font=face,fill=text,anchor="rm")
        samples.append(canvas)
    delta = ImageChops.difference(*samples)
    return delta,dict(box=list(delta.getbbox()),changed=delta_mask(*samples).histogram()[255])


def compare_scale(folder,first,second,reference):
    from PIL import Image, ImageChops
    with Image.open(folder/first["image_path"]) as a,Image.open(folder/second["image_path"]) as b:
        check(ImageChops.difference(ImageChops.difference(a,b),reference).getbbox() is None,
              "cross-scale change not confined to numeric tick labels")


def summary(scenes):
    report = {}
    for kind in ("bar","line","all"):
        subset = [s for s in scenes if kind=="all" or s["kind"]==kind]
        if not subset:
            continue
        moves = [m for s in subset for m in s["movements"]]
        changed = [n for s in subset for n in s["measurement"]["changed"]]
        def hist(values):
            return {str(k):v for k,v in sorted(Counter(values).items())}
        report[kind] = dict(scenes=len(subset),changed_pixel_range=[min(changed),max(changed)],
                            adjacent_shifts=hist(p for j,m in enumerate(moves) if j%3!=1 for p in m["pixels"]),
                            full_shifts=hist(p for m in moves[1::3] for p in m["pixels"]),
                            max_abs_rounding_error=max(abs(d) for m in moves for d in m["errors"]),
                            gap_range_counts=hist(s["gap_range"] for s in subset),
                            min_gap=min(min(s["gaps"]) for s in subset))
    return report


def run(root,font=None):
    from build_shift_v31 import build
    rows,meta = build(root,images=True) if font else build(root)
    folder = root/"data"
    trios = groups(rows)
    if font:
        from PIL import ImageFont
        from build_difference_v3 import GEOMETRY
        from build_release_data import TEXT
        size,plot,bg,palette = GEOMETRY["train"]
        check(size==SIZE and plot==PLOT and sha(font)==meta["font"] and
              all(q["color"] in palette for q in rows),"layout, palette or font mismatch")
        face = ImageFont.truetype(str(font),17)
    else:
        saved = load(folder/"pixels.json")
    scales,scenes = {},[]
    for step,limit in sorted({(q["tick_step"],q["top_tick"]) for q in rows}):
        key = f"{step}/{limit}"
        if font:
            boxes = []
            for t in range(0,limit+1,step):
                x1,y1,x2,y2 = face.getbbox(str(t),anchor="rm")
                x,y = PLOT[0]-12,y_at(t,limit)
                boxes.append([x+x1,y+y1,x+x2,y+y2])
        else:
            boxes = saved["ticks"][key]["boxes"]
        scales[key] = ticks(step,limit,boxes)
    for i,trio in enumerate(trios):
        measured = measure(folder,trio,face,bg,TEXT) if font else saved["scenes"][i]["measurement"]
        scenes.append(scene(trio,measured))
    if font:
        reference,tick_change = tick_reference(face,bg,TEXT)
    else:
        tick_change = saved["scale_ticks"]
    x1,y1,x2,y2 = tick_change["box"]
    check(0<=x1<x2<PLOT[0] and 0<=y1<y2<=SIZE[1] and
          0<tick_change["changed"]<=(x2-x1)*(y2-y1),"unverified tick region")
    pairs = []
    for n in range(8):
        check(scenes[n]["measurement"]["centers"]==scenes[n+8]["measurement"]["centers"],
              "different measured points across scales")
        for (first,_),(second,_) in zip(trios[n],trios[n+8],strict=True):
            scale_pair(first,second)
            if font:
                compare_scale(folder,first,second,reference)
            pairs.append([first["case_id"],second["case_id"]])
    result = dict(scope="Original PNG pixels only. Positive shifts move upward. Replay checks stored results.",
                  script=sha(Path(__file__)),scanner=sha(P/"pixels_margin_v30.py"),
                  renderer=sha(P/"build_release_data.py"),manifest=sha(folder/"manifest.jsonl"),
                  font=meta["font"],positions=list(POSITIONS),ticks=scales,scenes=scenes,summary=summary(scenes),
                  scale_pairs=pairs,scale_ticks=tick_change)
    archive(folder,{"pixels.json":encode(result)},font is None)
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--font",type=Path)
    mode.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    print(run(args.root,args.font)["summary"])
