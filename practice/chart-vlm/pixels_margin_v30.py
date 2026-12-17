"""Measure source PNGs on first pass. Replay checks saved measurements, not model input pixels."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import re

from build_point_v18 import PANEL, catalog
from transfer_layout_v19 import P, archive, check, encode, load, read, sha

REGIMES = ("sub","one","multi")
SIZE = (752,480)
PLOT = (96,120,704,392)
XS = (157,278,400,522,643)


def y_at(value,limit):
    return PLOT[3]-round(value*((PLOT[3]-PLOT[1])/limit))


def grouped(rows):
    cells = {(q["scene"],q["regime"]):q for q in rows}
    check(len(rows)==len(cells)==48 and set(cells)=={(i,r) for i in range(1,17) for r in REGIMES},
          "expected 16 complete triplets")
    for field in ("case_id","image_path","image_sha256"):
        check(len({q[field] for q in rows})==48,"reused "+field)
    names = catalog()
    groups = []
    for scene in range(1,17):
        trio = [cells[scene,r] for r in REGIMES]
        ref = trio[0]
        h,l = ref["indices"]
        step,limit = ref["tick_step"],ref["top_tick"]
        check(step in (10,20) and limit>step and limit%step==0 and h!=l and 0<=min(h,l)<=max(h,l)<5,
              "bad scale or positions")
        group = ref["source_group"]
        kind,unit,labels = names[group]
        check(ref["chart_type"]==kind and ref["unit"]==unit and ref["operand_labels"]==[labels[h],labels[l]]
              and all(label in ref["question"] for label in ref["operand_labels"]), "labels or unit")
        fixed = ("indices","question","unit","source_group","chart_type","color","operand_labels",
                 "tick_step","top_tick","template_family")
        for q in trio:
            v = q["values"]
            check(q["value_labels"] is False and q["task"]=="difference" and len(v)==5 and
                  all(type(n) is int and 0<n<limit for n in v) and all(q[k]==ref[k] for k in fixed)
                  and all(v[i]==ref["values"][i] for i in range(5) if i!=h),"non-target drift")
            check(q["operands"]==[v[h],v[l]] and q["expected"]==v[h]-v[l]>0,"answer drift")
            check(re.fullmatch("[0-9a-f]{64}",q["image_sha256"]),"image digest")
        sub,one,multi = (q["expected"] for q in trio)
        check(sub<one==step<multi,"gap regime")
        groups.append(trio)
    return groups


def scan(column,kind,colour,background):
    """Locate a bar top or a filled point between its two outline pixels."""
    if kind=="bar":
        marked = [i for i,p in enumerate(column) if p==colour]
        check(marked and marked==list(range(marked[0],PLOT[3])),"broken bar centreline")
        return marked[0]
    # Radius 7, with a one-pixel background outline. Lines may extend above or below it.
    centers = [y for y in range(7,len(column)-7) if column[y]==colour
               and column[y-7]==column[y+7]==background and column[y-6:y+7]==[colour]*13]
    check(len(centers)==1,"ambiguous line marker centre")
    return centers[0]


def inspect_change(images,points,i,j,h,kind):
    from PIL import Image, ImageChops, ImageDraw
    channels = ImageChops.difference(images[i],images[j]).split()
    mask = ImageChops.lighter(ImageChops.lighter(*channels[:2]),channels[2]).point(lambda n:255 if n else 0)
    allowed = Image.new("L",SIZE)
    draw = ImageDraw.Draw(allowed)
    if kind=="bar":
        x,y = points[i][h]
        draw.rectangle((x-32,points[j][h][1],x+32,y-1),fill=255)
        check(ImageChops.difference(mask,allowed).getbbox() is None,"not a high-bar extension")
    else:
        for k in (i,j):
            x,y = points[k][h]
            draw.line([tuple(v) for v in points[k][max(h-1,0):h+2]],fill=255,width=5)
            draw.ellipse((x-7,y-7,x+7,y+7),fill=255)
        check(ImageChops.subtract(mask,allowed).getbbox() is None,"change outside incident lines")
    box = mask.getbbox()
    check(box is not None,"no visible intervention")
    return dict(box=list(box),pixels=mask.histogram()[255])


def measure(folder,trio,background):
    from PIL import Image, ImageColor
    images,points = [],[]
    for q in trio:
        path = folder/q["image_path"]
        check(sha(path)==q["image_sha256"],"image changed")
        with Image.open(path) as img:
            check(img.size==SIZE and img.mode=="RGB" and img.format=="PNG","unexpected format")
            images.append(img.copy())
            colour = ImageColor.getrgb(q["color"])
            dots = [[x,scan([img.getpixel((x,y)) for y in range(SIZE[1])],q["chart_type"],colour,background)]
                    for x in XS]
            points.append(dots)
    h = trio[0]["indices"][0]
    changes = {f"{REGIMES[i]}-{REGIMES[j]}":inspect_change(images,points,i,j,h,trio[0]["chart_type"])
               for i,j in combinations(range(3),2)}
    return points,changes


def scene_record(trio,points,changes):
    ref = trio[0]
    h,l = ref["indices"]
    gaps = []
    for q,dots in zip(trio,points,strict=True):
        check(dots==[[x,y_at(v,q["top_tick"])] for x,v in zip(XS,q["values"],strict=True)],
              "measured centre mismatch")
        gaps.append(dots[l][1]-dots[h][1])
    check(0<gaps[0]<gaps[1]<gaps[2],"source gaps not ordered")
    pairs = list(combinations(range(3),2))
    check(set(changes)=={REGIMES[i]+"-"+REGIMES[j] for i,j in pairs},"incomplete comparisons")
    for i,j in pairs:
        item = changes[REGIMES[i]+"-"+REGIMES[j]]
        x1,y1,x2,y2 = item["box"]
        check(0<=x1<x2<=SIZE[0] and 0<=y1<y2<=SIZE[1] and 0<item["pixels"]<=(x2-x1)*(y2-y1),
              "invalid difference box")
        if ref["chart_type"]=="bar":
            check(item["box"]==[XS[h]-32,points[j][h][1],XS[h]+33,points[i][h][1]]
                  and item["pixels"]==65*(gaps[j]-gaps[i]),"bar difference drift")
        else:
            local = [v for idx in (i,j) for _,v in points[idx][max(h-1,0):h+2]]
            check(XS[max(0,h-1)]-7<=x1 and x2<=XS[min(h+1,4)]+8 and
                  min(local)-7<=y1 and y2<=max(local)+8,"line difference drift")
    return dict(scene=ref["scene"],chart_type=ref["chart_type"],images=[q["image_sha256"] for q in trio],
                centers=points,gaps=gaps,changes=changes)


def ticks(step,limit,boxes):
    values = range(0,limit+1,step)
    ys = [y_at(t,limit) for t in values]
    check(len(boxes)==len(ys) and all(0<=x1<x2<PLOT[0] and y1<=y<y2 for (x1,y1,x2,y2),y in zip(boxes,ys)),
          "tick box geometry")
    gap = min(a[1]-b[3] for a,b in zip(boxes,boxes[1:]))
    check(gap>=0,"overlapping tick labels")
    return dict(boxes=boxes,clearance=gap,min_spacing=min(a-b for a,b in zip(ys,ys[1:])))


def run(root,font=None):
    folder = root/"data"
    manifest = folder/"manifest.jsonl"
    rows = read(manifest)
    groups = grouped(rows)
    expected_font = load(PANEL/"audit.json")["font"]
    if font is not None:
        from PIL import ImageColor, ImageFont
        from build_difference_v3 import GEOMETRY
        size,plot,bg,palette = GEOMETRY["train"]
        check((size,plot)==(SIZE,PLOT) and sha(font)==expected_font
              and all(q["color"] in palette for q in rows),"renderer settings changed")
        face = ImageFont.truetype(str(font),17)
        background = ImageColor.getrgb(bg)
    else:
        saved = load(folder/"pixels.json")
    scales,scenes = {},[]
    for step,limit in sorted({(q["tick_step"],q["top_tick"]) for q in rows}):
        key = f"{step}/{limit}"
        if font is not None:
            boxes = []
            for t in range(0,limit+1,step):
                x1,y1,x2,y2 = face.getbbox(str(t),anchor="rm")
                x,y = PLOT[0]-12,y_at(t,limit)
                boxes.append([x+x1,y+y1,x+x2,y+y2])
        else:
            boxes = saved["ticks"][key]["boxes"]
        scales[key] = ticks(step,limit,boxes)
    for index,trio in enumerate(groups):
        if font is not None:
            points,changes = measure(folder,trio,background)
        else:
            item = saved["scenes"][index]
            points,changes = item["centers"],item["changes"]
            for q in trio:
                if (folder/"images").exists():
                    check(sha(folder/q["image_path"])==q["image_sha256"],"image drift")
        scenes.append(scene_record(trio,points,changes))
    ranges = {r:[min(v),max(v)] for r,v in zip(REGIMES,zip(*(s["gaps"] for s in scenes)),strict=True)}
    result = dict(scope="Source PNGs only. Replay validates stored measurements. No model-space precision claim.",
                  script=sha(Path(__file__)),manifest=sha(manifest),font=expected_font,
                  renderer=sha(P/"build_release_data.py"),geometry=sha(P/"build_difference_v3.py"),
                  regimes=list(REGIMES),ticks=scales,gap_ranges=ranges,scenes=scenes)
    archive(folder,{"pixels.json":encode(result)},font is None)
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    opt = cli.add_mutually_exclusive_group(required=True)
    opt.add_argument("--font",type=Path)
    opt.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    report = run(args.root,args.font)
    print("Source pixel ranges",report["gap_ranges"],"minimum tick gap",
          min(q["clearance"] for q in report["ticks"].values()))
