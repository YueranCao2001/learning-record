"""Post-screen check on the same questions, changing only the foreground RGB."""
import argparse
from pathlib import Path

from audit_palette_v28 import before
from pixels_palette_v28 import inspect_pair
from transfer_layout_v19 import archive, check, encode, lines, load, read_cases, sha


ALT = {"a":"#206855", "b":"#71428D"}
PILOT = "d0296f8872712efd6b08ae5e7d3cb209eb58452e061e7f9a44e2b502356e8af7"
PIXELS = "25875821c0e357800586f2606b967b9fc8ed410ffa1edbf312ba159a371c087a"


def render(folder, items, font):
    from build_difference_v3 import GEOMETRY, SOURCES
    from build_release_data import Layout, render as draw
    sources = {s.group:s for pool in SOURCES["train"].values() for s in pool}
    size,plot,bg,_ = GEOMETRY["train"]
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for q in items[::3]:
        step = q["tick_step"]
        layout = Layout(q["template_family"],size,plot,step,q["top_tick"],False,step==20,bg)
        draw(folder/q["image_path"],q["chart_type"],sources[q["source_group"]],layout,
             q["values"],ALT[q["view"]],font)


def changed(items, hashes):
    paths = {q["image_path"] for q in items}
    check(paths==set(hashes) and len(set(hashes.values()))==len(paths)==48 and
          not set(hashes.values()) & {q["image_sha256"] for q in items}, "image set")
    return [dict(q,color=ALT[q["view"]],image_sha256=hashes[q["image_path"]]) for q in items]


def prepare(root, font=None):
    pilot = before(root,True)
    check(pilot["may_train"] is False and sha(root/"scores/pilot.json")==PILOT and
          sha(root/"data/pixels.json")==PIXELS, "unexpected pilot")
    items = list(read_cases(root/"pilot/combined.jsonl").values())
    folder = root/"alternate"
    if font:
        check(sha(font)==load(root/"data/audit.json")["font"], "font")
        render(folder,items,font)
        hashes = {q["image_path"]:sha(folder/q["image_path"]) for q in items[::3]}
    else:
        hashes = {q["image_path"]:q["image_sha256"] for q in read_cases(folder/"combined.jsonl").values()}
    alt = changed(items,hashes)
    masks = []
    pilot_masks = load(root/"data/pixels.json")["panels"]["pilot"]
    for a,b in zip(items[::3],alt[::3],strict=True):
        m = pilot_masks[a["scene"]-1]
        check(m[a["view"]]==a["image_sha256"],"mask source")
        expected = dict(scene=a["scene"],a=a["image_sha256"],b=b["image_sha256"],
                        box=m["box"],changed=m["changed"])
        if font:
            check(sha(root/"pilot"/a["image_path"])==a["image_sha256"], "pilot image")
            original = dict(a,image_path="pilot/"+a["image_path"])
            new = dict(b,image_path="alternate/"+b["image_path"])
            check(inspect_pair(root,original,new)==expected, "pixel drift")
        masks.append(expected)
    report = dict(scope="Post-hoc only. Same 24 scenes, two more colours. No change to training decision.",
                  pilot=PILOT,pixels=PIXELS,colors=ALT,script=sha(Path(__file__)),masks=masks)
    archive(folder,{"combined.jsonl":lines(alt),"audit.json":encode(report)},not font)
    return alt


if __name__=="__main__":
    arg = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    arg.add_argument("--root",required=True,type=Path)
    mode = arg.add_mutually_exclusive_group(required=True)
    mode.add_argument("--font",type=Path)
    mode.add_argument("--replay",action="store_true")
    args = arg.parse_args()
    print(len(prepare(args.root,args.font)),sha(args.root/"alternate/combined.jsonl"))
