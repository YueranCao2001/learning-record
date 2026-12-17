"""Independent geometry and foreground-mask checks before the palette probe."""
import argparse
from collections import Counter
from pathlib import Path

from build_palette_v28 import verify
from transfer_layout_v19 import archive, check, encode, load, sha


def inspect_pair(folder, a, b):
    from build_difference_v3 import GEOMETRY
    from PIL import Image, ImageColor, ImageChops
    size, (left, top, right, bottom), _, _ = GEOMETRY["train"]
    check(a["values"] == b["values"] and a["top_tick"] == b["top_tick"]
          and a["color"] != b["color"], "wrong pair")
    colors = [ImageColor.getrgb(q["color"]) for q in (a,b)]
    points = [(left + round((i + 0.5) * (right - left) / 5),
               bottom - round(v * ((bottom - top) / a["top_tick"])))
              for i,v in enumerate(a["values"])]
    with Image.open(folder/a["image_path"]) as first, Image.open(folder/b["image_path"]) as second:
        for img, color in zip((first,second), colors, strict=True):
            check(img.size == size and img.mode == "RGB", "format")
            check(all(img.getpixel(p) == color for p in points), "unexpected marker center")
        box = ImageChops.difference(first,second).getbbox()
        # Line markers extend six foreground pixels past the centre. The
        # background outline at radius seven is excluded by getbbox().
        radius = 6 if a["chart_type"]=="line" else 0
        lo = min(y for _,y in points) - radius
        hi = max(y for _,y in points) + radius + 1 if radius else bottom
        check(box and left <= box[0] < box[2] <= right+1 and lo <= box[1] < box[3] <= hi,
              "change outside the plotted marks")
        # PNG draw calls use flat RGB. Every changed pixel must be the colour swap.
        def pixels(img):
            return img.get_flattened_data() if hasattr(img, "get_flattened_data") else img.getdata()
        changed = Counter((x,y) for x,y in zip(pixels(first),pixels(second),strict=True) if x!=y)
        check(set(changed) == {tuple(colors)}, "non-colour pixel drift")
        return dict(scene=a["scene"], a=a["image_sha256"], b=b["image_sha256"],
                    box=list(box), changed=changed[tuple(colors)])


def measure(root, data, font):
    from build_difference_v3 import GEOMETRY
    from PIL import ImageFont
    face = ImageFont.truetype(str(font),17)
    _, (_, top, _, bottom), _, _ = GEOMETRY["train"]
    clearances = {}
    for step, limit in sorted({(q["tick_step"],q["top_tick"]) for q in data["pilot"]+data["palette"]}):
        text = []
        for tick in range(0,limit+1,step):
            y = bottom-round(tick*((bottom-top)/limit))
            _, t, _, b = face.getbbox(str(tick),anchor="rm")
            text.append((y+t,y+b))
        gap = min(x[0]-y[1] for x,y in zip(text,text[1:]))
        check(gap >= 0, "tick text overlap")
        clearances[str(step)+"/"+str(limit)] = gap
    panels = {}
    for name,folder in (("pilot","pilot"),("palette","data")):
        pairs = {}
        for q in data[name]:
            if q["task"] == "difference":
                pairs.setdefault(q["scene"], []).append(q)
        panels[name] = [inspect_pair(root/folder,*pair) for pair in pairs.values()]
    return dict(panels=panels, clearances=clearances)


def run(root, font=None):
    data, meta = verify(root, images=font is not None)
    dest = root/"data"
    if font:
        check(sha(font)==meta["font"], "font changed")
        values = measure(root, data, font)
    else:
        item = load(dest/"pixels.json")
        values = dict(panels=item["panels"],clearances=item["clearances"])
    check(values["clearances"] and min(values["clearances"].values())>=0,"tick labels")
    for group,n in (("pilot",24),("palette",48)):
        rows = [q for q in data[group] if q["task"]=="difference"]
        panels = values["panels"][group]
        check(len(panels)==n and len(rows)==2*n, "coverage")
        for item,x,y in zip(panels,rows[::2],rows[1::2],strict=True):
            check(item["a"]==x["image_sha256"] and item["b"]==y["image_sha256"] and
                  item["scene"]==x["scene"]==y["scene"] and item["changed"]>0, "pair drift")
    result = dict(audit=sha(dest/"audit.json"),script=sha(Path(__file__)),**values)
    archive(dest,{"pixels.json":encode(result)},font is None)
    print("Minimum gaps in pixels",values["clearances"])
    for name,part in values["panels"].items():
        print(name,len(part),sum(q["changed"] for q in part))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    opt = cli.add_mutually_exclusive_group(required=True)
    opt.add_argument("--font",type=Path)
    opt.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    run(args.root,args.font)
