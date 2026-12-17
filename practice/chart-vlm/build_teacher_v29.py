"""Same 48 reserved, never-trained v28 scenes for direct and text-only controls."""
import argparse
from pathlib import Path
from shutil import copyfile

from audit_palette_v28 import parent
from build_palette_v28 import verify
from controls_palette_v28 import supply
from transfer_layout_v19 import P, archive, check, encode, lines, load, sha


V28 = P/"results/2026-12-17/palette-v28"
DESIGN = P/"teacher-design-v29.json"
PIN = "c6c09dc86613ae071ee9ecbd3a61bfabe85e987a3e0bd03df496b3d00977ae87"
BLOCKS = ("first","second")


def checked_design():
    check(sha(DESIGN)==PIN,"design changed")
    design = load(DESIGN)
    for folder,section in ((V28,"source"),(P,"protocol")):
        for path,digest in design[section].items():
            check(sha(folder/path)==digest,"source changed: "+path)
    check(parent()==design["parent"] and load(V28/"scores/pilot.json")["may_train"] is False,
          "parent or unused pool changed")
    return design


def controls(training):
    check(len(training)==len({q["image_sha256"] for q in training})==
          len({tuple(q["operands"]) for q in training})==48,"training duplicates")
    prompts = {}
    for i,q in enumerate(training):
        check(q["copy"]==1 and q["scene"]==i+1 and q["task"]=="difference" and
              q["split"]=="train" and q["value_labels"] is False and
              q["operands"]==[q["values"][k] for k in q["indices"]] and
              q["expected"]==q["operands"][0]-q["operands"][1],"not an original training question")
        given,calc = supply(q,q["operands"])
        for mode,question in (("given_text",given),("arithmetic",calc)):
            prompts.setdefault(BLOCKS[i//24],[]).append(dict(
                case_id=q["case_id"]+"-"+mode,series_id=q["case_id"],condition=mode,
                question=question,expected=q["expected"],unit=q["unit"]))
    check(len({r["question"] for part in prompts.values() for r in part})==96,"duplicated text")
    return prompts


def build(root,replay,source=None,images=False):
    design = checked_design()
    pool,audit = verify(V28)
    training = [q for q in pool["plain"] if q["copy"]==1]
    prompts = controls(training)
    folder = root/"data"
    if not replay:
        check(not folder.exists() and source is not None,"new output and source required")
        (folder/"images").mkdir(parents=True)
    for q in training:
        path = folder/q["image_path"]
        if not replay:
            copyfile(source/q["image_path"],path)
        if images or not replay:
            check(sha(path)==q["image_sha256"],"image drift")
    meta = dict(design=PIN,script=sha(Path(__file__)),source=design["source"],cases=len(training),
                unique_inputs=96,source_manifest=audit["manifests"]["plain"],
                note="Only first views. One shared student manifest. No v28 diagnostic scenes.")
    files = {"audit.json":encode(meta),"manifest.jsonl":lines(training)}
    files.update({k+".jsonl":lines(rows) for k,rows in prompts.items()})
    archive(folder,files,replay)
    return training,prompts


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--root",type=Path,required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source",type=Path)
    mode.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    print(len(build(args.root,args.replay,args.source)[0]),sha(args.root/"data/manifest.jsonl"))
