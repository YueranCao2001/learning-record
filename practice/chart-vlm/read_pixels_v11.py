"""Conservative pixel-only reader for the project's lossless five-category chart style.

The input is an RGB image, an original question, and the font used to draw it.
No manifest, scene names, saved positions or model outputs are used. A mismatched
axis, unreadable label or unverified plot produces an abstention.
"""
from functools import lru_cache
from pathlib import Path
import re

from PIL import Image, ImageChops, ImageDraw, ImageFont


# Style constants for the axes and text. Background and data ink are measured.
AXIS = (96, 113, 126)
GRID = (195, 204, 209)
TEXT = (23, 40, 55)
QUESTIONS = (
    r"请算出「([^「」]{1,12})」比「([^「」]{1,12})」多出的数量，单位为([\u4e00-\u9fff]{1,4})。",
    r"图中「([^「」]{1,12})」和「([^「」]{1,12})」的差值是多少([\u4e00-\u9fff]{1,4})？",
)


class Unsupported(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise Unsupported(reason)


@lru_cache(maxsize=12)
def face(font, size):
    return ImageFont.truetype(str(font), size)


@lru_cache(maxsize=1024)
def glyph(font, size, background, text, anchor, width, height):
    tile = Image.new("RGB", (width, height), background)
    x = {"r":width, "m":width//2, "l":0}[anchor[0]]
    ImageDraw.Draw(tile).text((x, height//2), text, fill=TEXT, font=face(font,size), anchor=anchor)
    return tile.tobytes()


def axes(image):
    # First locate the L by exact ink. Its two-pixel baseline starts at bottom.
    diff = ImageChops.difference(image, Image.new("RGB", image.size, AXIS))
    r,g,b = diff.split()
    mask = ImageChops.lighter(ImageChops.lighter(r,g),b).point(lambda i: 255 if i == 0 else 0)
    box = mask.getbbox()
    require(box is not None, "axis_missing")
    left, top, end, base = box
    right, bottom = end-1, base-2
    require(left >= 72 and top >= 55 and right-left >= 460 and bottom-top >= 120
            and bottom+43 < image.height and right <= image.width-1, "axis_geometry")
    require(mask.crop((left,top,left+1,bottom)).getextrema() == (255,255)
            and mask.crop((left,bottom,right+1,bottom+1)).getextrema() == (255,255), "axis_shape")
    return left,top,right,bottom


def calibration(image, box, font, bg):
    left,top,_,bottom = box
    # An unobscured strip just inside the vertical axis exposes all grid rows.
    pixels = image.load()
    ticks = [y for y in range(bottom-1,top-1,-1) if pixels[left+3,y] == GRID]
    require(len(ticks) >= 2 and ticks[-1] == top, "grid_missing")
    scale = (bottom-top)/len(ticks)
    require(scale >= 24 and all(abs(bottom-y-i*scale) <= 0.5
                                for i,y in enumerate(ticks,1)), "grid_spacing")

    def label(y):
        return image.crop((left-72,y-11,left-12,y+11)).tobytes()

    def number(value):
        return glyph(font,17,bg,str(value),"rm",60,22)

    first = label(ticks[0])
    # More than one unit per pixel would make integer recovery ambiguous.
    candidates = [s for s in range(1,int(scale)+1) if number(s) == first]
    require(len(candidates) == 1, "unreadable_tick")
    step = candidates[0]
    require(all(label(y) == number(i*step) for i,y in enumerate([bottom]+ticks)), "tick_mismatch")
    return step, ticks


def identify(image, box, xs, names, unit, font, bg):
    left,top,right,bottom = box
    width = 20*(len(unit)+3)+4
    unit_tile = image.crop((left,top-45,left+width,top-19)).tobytes()
    require(unit_tile == glyph(font,20,bg,"单位："+unit,"lm",width,26), "unit_mismatch")
    half = (right-left)//10 - 1
    tiles = [image.crop((x-half,bottom+12,x+half,bottom+42)).tobytes() for x in xs]
    indices = []
    for name in names:
        require(face(font,21).getlength(name) < 2*half, "label_too_wide")
        target = glyph(font,21,bg,name,"mm",2*half,30)
        matches = [i for i,tile in enumerate(tiles) if tile == target]
        require(len(matches) == 1, "label_not_unique")
        indices.append(matches[0])
    require(indices[0] != indices[1], "same_category")
    return indices


def marks(image, box, xs, bg):
    left,top,right,bottom = box
    crop = image.crop((left+2,top,right+1,bottom))
    colors = crop.getcolors(maxcolors=4096)
    require(colors, "nonflat_colors")
    data = sorted(((n,c) for n,c in colors if c not in (bg,TEXT,AXIS,GRID)), reverse=True)
    require(data and data[0][0] >= 300, "no_data_ink")
    ink = data[0][1]
    pixels = image.load()
    columns = [[y for y in range(top,bottom) if pixels[x,y] == ink] for x in xs]
    require(all(columns), "missing_mark")
    if all(c[-1] == bottom-1 for c in columns):
        return "bar", ink, [c[0] for c in columns]
    # A line marker has a 13-pixel filled core; its lower rim sets the centre.
    return "line", ink, [c[-1]-6 for c in columns]


def verify_plot(image, box, xs, ys, ticks, values, kind, ink, font, bg):
    # Reject if inferred points cannot account for the interior pixels including
    # optional value labels. This catches holes, stray marks and wrong rounding.
    left,top,right,bottom = box
    canvas = Image.new("RGB",image.size,bg)
    pen = ImageDraw.Draw(canvas)
    for y in ticks:
        pen.line((left,y,right,y),fill=GRID)
    points = list(zip(xs,ys,strict=True))
    if kind == "bar":
        for x,y in points:
            pen.rectangle((x-32,y,x+32,bottom-1),fill=ink)
    else:
        pen.line(points,fill=ink,width=5)
        for x,y in points:
            pen.ellipse((x-7,y-7,x+7,y+7),fill=ink,outline=bg)
    interior = (left+2,top,right+1,bottom)
    observed = image.crop(interior).tobytes()
    if observed == canvas.crop(interior).tobytes():
        return False
    for (x,y),v in zip(points,values,strict=True):
        pen.text((x,y-15),str(v),fill=TEXT,font=face(font,17),stroke_width=2,stroke_fill=bg,anchor="mm")
    require(observed == canvas.crop(interior).tobytes(), "unverified_plot")
    return True


def read_difference(image, question, font):
    """Return a numeric result with pixel evidence, or answer=None and a reason."""
    try:
        require(image.mode == "RGB", "expected_rgb")
        match = next((m for q in QUESTIONS if (m := re.fullmatch(q,question))), None)
        require(match is not None, "unsupported_question")
        a,b,unit = match.groups()
        font = Path(font)
        bg = image.getpixel((0,0))
        box = axes(image)
        left,top,right,bottom = box
        step,ticks = calibration(image,box,font,bg)
        pitch = (right-left)/5
        xs = [left+round((i+0.5)*pitch) for i in range(5)]
        indices = identify(image,box,xs,(a,b),unit,font,bg)
        kind,ink,measured = marks(image,box,xs,bg)
        scale = (bottom-top)/(len(ticks)*step)
        values = [round((bottom-y)/scale) for y in measured]
        ys = [bottom-round(v*scale) for v in values]
        require(measured == ys and all(top < y < bottom for y in ys), "ambiguous_mark")
        annotated = verify_plot(image,box,xs,ys,ticks,values,kind,ink,font,bg)
        operands = [values[i] for i in indices]
        return dict(answer=operands[0]-operands[1], unit=unit, operands=operands,
                    tick_step=step, tick_count=len(ticks), chart_type=kind, value_labels=annotated,
                    plot=list(box), points=[[xs[i],ys[i]] for i in indices])
    except Unsupported as exc:
        return dict(answer=None,reason=str(exc))
