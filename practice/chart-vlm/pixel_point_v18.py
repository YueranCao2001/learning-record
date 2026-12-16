"""Validate v18 movements directly in the unlabelled PNGs before fitting."""
from collections import Counter

from pixel_step_v17 import require


def centers(image, row, plot):
    """Measure all five y coordinates along the category centers."""
    from PIL import ImageColor

    left, top, right, bottom = plot
    scale = (bottom-top)/160
    ink = ImageColor.getrgb(row["color"])
    points = []
    for i, value in enumerate(row["values"]):
        x = left + round((i+.5)*((right-left)/5))
        ys = [y for y in range(top-7,bottom+8) if image.getpixel((x,y)) == ink]
        require(ys, "missing ink")
        if row["chart_type"] == "bar":
            y = ys[0]
            require(ys == list(range(y,bottom)), "bar ink discontinuity")
        else:
            # A radius-seven marker has a contrasting one-pixel outline.
            y = (ys[0]+ys[-1])//2
            require(ys == list(range(y-6,y+7)), "marker ink discontinuity")
        require(y == bottom-round(value*scale), "ink disagrees with coordinate")
        points.append((x,y))
    return points


def check_pair(folder, a, b):
    from PIL import Image, ImageChops, ImageDraw
    from build_difference_v3 import GEOMETRY

    size, plot, _, _ = GEOMETRY["train"]
    fields = ("indices","color","moving","chart_type","question","scene")
    require(all(a[k] == b[k] for k in fields), "changed scene")
    require(a["moving"] in ("high","low") and a["chart_type"] in ("bar","line"), "invalid chart")
    high, low = a["indices"]
    require(0 <= high < 5 and 0 <= low < 5 and high != low, "invalid operands")
    index, sign = (high,1) if a["moving"] == "high" else (low,-1)
    offset = b["offset"]
    require(a["offset"] == 0 and offset in (1,5), "bad offset")
    for r in (a,b):
        require(r["value_labels"] is False and r["tick_step"] == 20 and r.get("top_tick",160) == 160,
                "unexpected layout")
        values = r["values"]
        require(len(values) == 5 and r["operands"] == [values[high],values[low]] and
                r["gap"] == r["expected"] == values[high]-values[low] > 0, "bad numerical target")
    expected = list(a["values"])
    expected[index] += sign*offset
    require(b["values"] == expected, "unplanned point change")
    with Image.open(folder/a["image_path"]) as first, Image.open(folder/b["image_path"]) as second:
        require(first.mode == second.mode == "RGB" and first.size == second.size == size, "image layout")
        old, new = centers(first,a,plot), centers(second,b,plot)
        x, y = old[index]
        dy = new[index][1]-y
        require(-dy*sign in ((1,2) if offset == 1 else (8,9)), "wrong displacement")
        require(all(old[j] == new[j] for j in range(5) if j != index), "stationary point moved")
        diff = ImageChops.difference(first,second)
        require(diff.getbbox(), "identical images")
        draw = ImageDraw.Draw(diff)
        if a["chart_type"] == "bar":
            draw.rectangle((x-32,min(y,y+dy),x+32,max(y,y+dy)-1),fill=0)
        else:
            # The only eligible pixels are on the old/new incident segments or marker.
            for points in (old,new):
                draw.line(points[max(0,index-1):index+2],fill=0,width=5)
                cx, cy = points[index]
                draw.ellipse((cx-7,cy-7,cx+7,cy+7),fill=0)
        require(not diff.getbbox(), "change outside target region")
        return y, y+dy


def verify_pixels(folder, arms):
    result = {}
    for split, n, offsets in (("difference",24,(1,)),("probe",16,(1,5))):
        rows = [r for r in arms[split] if r["task"] == "difference"]
        by_key = {(r["scene"],r["offset"]):r for r in rows}
        expected = {(i,v) for i in range(1,n+1) for v in (0,*offsets)}
        require(len(rows) == len(by_key) and set(by_key) == expected, "incomplete scene grid")
        scenes = []
        counts = {str(v):Counter() for v in offsets}
        for i in range(1,n+1):
            for offset in offsets:
                y0, y1 = check_pair(folder,by_key[i,0],by_key[i,offset])
                counts[str(offset)][str(abs(y1-y0))] += 1
                scenes.append(dict(scene=i,offset=offset,y_before=y0,y_after=y1,dy=y1-y0))
        result[split] = dict(scenes=scenes,movement_px={v:dict(c) for v,c in counts.items()})
    return result
