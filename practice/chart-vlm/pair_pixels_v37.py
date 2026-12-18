"""Fixed-canvas diagnostic only. No new weights, veto, or holdout decisions."""
import argparse
from pathlib import Path
import re

import transfer_splice_v37 as v
from score_dev import read_cases
from score_prompt_v10 import parse

AUDIT = "88ec9d490b8bc72ced046058f5ad9166160274042977d80083c6a5274c1371d9"
VETO = "586dd855e5aef386d8f88b212131da8eb9f49eff53d2a2a967269098d7037844"
ARMS = ("coarse", "fine")


def position(value, arm):
    v.check(arm in ARMS and 0 <= value <= 400, "invalid pixel input")
    if arm == "coarse":
        return 680 - 2*(400 - v.y_at(value,400))
    return 680 - round(value*560/400)


def render(q, path, geometry, font):
    from PIL import Image, ImageDraw
    from build_difference_v3 import GEOMETRY
    from build_release_data import TEXT, get_font
    src = geometry["metrics"][q["source_group"]]
    face = {s:get_font(font,s) for s in (17,20,21,32)}
    image = Image.new("RGB",(768,768),GEOMETRY["train"][2])
    draw = ImageDraw.Draw(image)
    draw.text((96,45),src["title"],font=face[32],fill=TEXT,anchor="lm")
    draw.text((96,88),"单位："+src["unit"],font=face[20],fill=TEXT,anchor="lm")
    for tick in range(0,401,20):
        y = position(tick,q["arm"])
        draw.line((96,y,704,y),fill="#C3CCD1",width=1)
        draw.text((84,y),str(tick),font=face[17],fill=TEXT,anchor="rm")
    draw.line((96,120,96,680,704,680),fill="#60717E",width=2)
    for x,label in zip(v.XS,src["labels"],strict=True):
        draw.text((x,707),label,font=face[21],fill=TEXT,anchor="mm")
    points = list(zip(v.XS,q["ys"],strict=True))
    color = q["color"]
    if q["chart_type"]=="bar":
        for x,y in points:
            draw.rectangle((x-32,y,x+32,679),fill=color)
    else:
        draw.line(points,fill=color,width=5)
        for x,y in points:
            draw.ellipse((x-7,y-7,x+7,y+7),fill=color,outline=image.getpixel((0,0)),width=1)
    image.save(path,format="PNG")


def build(root, font):
    data = root/"transfer/data"
    dest = root/"pixel-pair/data"
    v.check(v.sha(data/"audit.json")==AUDIT and v.sha(root/"scores/transfer.json")==VETO,
            "not the v37 veto panel")
    audit = v.load(data/"audit.json")
    v.check(v.sha(data/v.MANIFEST)==audit["manifest"], "source changed")
    source = [q for q in v.read(data/v.MANIFEST) if q["tick_step"]==20 and not q["value_labels"]]
    v.check(len(source)==48 and all(q["top_tick"]==400 for q in source),"wrong subset")
    if font:
        import PIL
        v.check(audit["environment"]==dict(font=v.sha(font),pillow=PIL.__version__),"render settings")
        (dest/"images").mkdir(parents=True,exist_ok=False)
    else:
        saved = read_cases(dest/v.MANIFEST)
    rows, images = [], {}
    for q in source:
        for arm in ARMS:
            stem = q["image_id"]+"-"+arm
            ys = [position(a,arm) for a in q["values"]]
            row = dict(q, case_id=q["case_id"]+"-"+arm, original=q["case_id"], arm=arm,
                       image_id=stem, image_path="images/"+stem+".png", ys=ys)
            if stem not in images:
                path = dest/row["image_path"]
                if font:
                    render(row,path,audit["geometry"],font)
                digest = v.sha(path) if path.exists() else saved[row["case_id"]]["image_sha256"]
                v.check(re.fullmatch("[0-9a-f]{64}",digest), "invalid image digest")
                images[stem] = digest
            rows.append(dict(row,image_sha256=images[stem]))
    v.check(len(images)==16 and len(set(images.values()))>=8, "scene coverage")
    delta = {q["scene"]:[b-a for a,b in zip(q["ys"],r["ys"],strict=True)]
             for q,r in zip(rows[::2],rows[1::2],strict=True)}
    for q,r in zip(rows[::2],rows[1::2],strict=True):
        v.check(any(delta[q["scene"]])==(q["image_sha256"]!=r["image_sha256"]),"raster mismatch")
    info = dict(scope="Fixed 768 square, 560 px plot. Paired rounding diagnostic on reused scenes only.",
                source=AUDIT, veto=VETO, by_scene_pixel_changes=delta, images=images,
                distinct_y={a:len({position(i,a) for i in range(401)}) for a in ARMS})
    v.archive(dest, {v.MANIFEST:v.lines(rows),"audit.json":v.encode(info)}, font is None)
    print("distinct positions",info["distinct_y"],"unique images",len(set(images.values())))
    return dest/v.MANIFEST


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--font", type=Path)
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    build(args.root,args.font)
