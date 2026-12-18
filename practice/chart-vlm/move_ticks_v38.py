"""Post-hoc intervention on already seen v38 scenes. No rescoring, no candidate selection."""
import argparse
from pathlib import Path
import re

from build_ticks_v38 import (XS, SIZE, PLOT, TOP, STEP, inverse, scan, build, lines, encode,
                             archive, check, read, load, sha)
from probe_ticks_v38 import DIAGNOSTIC

OFFSETS = (5,10,15)


def move(q, probe, delta):
    check(delta in OFFSETS and q["position"]=="inside" and q["role"] in ("high","low")
          and probe["reference"]==q["case_id"] and probe["role"]=="offset", "wrong target")
    idx, values = q["point"], list(q["values"])
    rank = sorted(values).index(q["expected"])
    check(values[idx]==q["expected"] and q["expected"]%STEP==probe["expected"], "label drift")
    floor = q["expected"]//STEP*STEP
    values[idx] = floor+delta
    check(len(set(values))==5 and sorted(values).index(values[idx])==rank and
          10<=values[idx]<=TOP-10, "overlap or rank drift")
    stem = "move-v38-%02d-%02d" % (q["scene"],delta)
    common=dict(values=values,source_image=q["image_sha256"],image_id=stem,
                image_path="images/"+stem+".png",floor=floor,offset=delta)
    return [dict(q,**common,case_id=stem+"-read",role="direct",expected=values[idx]),
            dict(probe,**common,case_id=stem+"-offset",reference=stem+"-read",expected=delta)]


def panel(root,font=None):
    data=root/"diagnostic/data"
    check(sha(data/"audit.json")==DIAGNOSTIC and sha(data/"combined.jsonl")==
          "926209546fdd94d805db8d2cb293c8dfe1fdff8fa38cbfce89df72b350bc4628","source mismatch")
    source=build(root)
    offsets={q["reference"]:q for q in read(data/"combined.jsonl")[48:80] if q["role"]=="offset"}
    rows=[]
    for q in source:
        if q["position"]=="inside":
            for d in OFFSETS:
                rows.extend(move(q,offsets[q["case_id"]],d))
    folder=root/"movement/data"
    manifest=folder/"manifest.jsonl"
    if font:
        import PIL
        from PIL import Image, ImageColor
        from build_difference_v3 import GEOMETRY, SOURCES
        from build_release_data import Layout, render
        env=load(data/"audit.json")
        check(not folder.exists() and sha(font)==env["font"] and PIL.__version__==env["pillow"],
              "environment or destination")
        sources={s.group:s for group in SOURCES["train"].values() for s in group}
        size,plot,bg,_=GEOMETRY["train"]
        check((size,plot)==(SIZE,PLOT),"geometry drift")
        (folder/"images").mkdir(parents=True)
    else:
        saved=load(folder/"audit.json")
        prior=read(manifest)
    mapping=inverse()
    centers,hashes={},set()
    repeats,unchanged=[],[]
    for n in range(0,len(rows),2):
        q=rows[n]
        key,path=q["image_id"],folder/q["image_path"]
        if font:
            src=sources[q["source_group"]]
            check(src.labels[q["point"]]==q["read_label"],"wrong category")
            layout=Layout(q["template_family"],size,plot,STEP,TOP,False,False,bg)
            render(path,q["chart_type"],src,layout,q["values"],q["color"],font)
            with Image.open(path) as img:
                check(img.size==SIZE and img.mode=="RGB" and img.format=="PNG","image format")
                centers[key]=[scan([img.getpixel((x,y)) for y in range(SIZE[1])],q["chart_type"],
                                   ImageColor.getrgb(q["color"]),ImageColor.getrgb(bg)) for x in XS]
        else:
            centers[key]=saved["centers"][key]
        check([mapping.get(y) for y in centers[key]]==q["values"],"ambiguous point")
        digest=sha(path) if font or path.exists() else prior[n]["image_sha256"]
        check(re.fullmatch("[0-9a-f]{64}",digest),"invalid hash")
        hashes.add(digest)
        if digest==q["source_image"]:
            unchanged.append(key)
        for r in rows[n:n+2]:
            r["image_sha256"]=digest
    train={(q["source_group"],q["point"],q["expected"]) for q in read(root/"data/ticks.jsonl") if q["role"]=="direct"}
    repeats=[q["image_id"] for q in rows[::2] if (q["source_group"],q["point"],q["expected"]) in train]
    check(len(hashes)==48 and unchanged==["move-v38-03-15","move-v38-12-15"],"image controls")
    meta=dict(scope="Post-hoc, same scenes, same rank. Two original images serve as repeat controls.",
              script=sha(Path(__file__)),source=DIAGNOSTIC,offsets=OFFSETS,centers=centers,
              unchanged=unchanged,training_target_repeats=repeats)
    archive(folder,{"manifest.jsonl":lines(rows),"audit.json":encode(meta)},not font)
    return manifest


if __name__=="__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--font",type=Path)
    group.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    print(panel(args.root,args.font))
