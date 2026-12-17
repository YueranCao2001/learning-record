"""Compare the base with the frozen v27 adapter without changing the pilot decision."""
import argparse
from pathlib import Path

from audit_palette_v28 import pilot, statistics
from transfer_layout_v19 import (REFERENCE, archive, check, encode, lines, load, read_cases,
                                 read_run, sha)


def compare(root, replay):
    report, parent, sizes = pilot(root, True)
    manifest = root/"pilot/combined.jsonl"
    base, layout, run = read_run(root/"probe/base",read_cases(manifest),
                                 load(REFERENCE),None,manifest)
    check(sizes==layout, "different input layout")
    rows = [dict(q,outputs={"base":base[q["case_id"]], **q["outputs"]}) for q in parent]
    summary = statistics(rows,("base","parent"))
    check(all(q["parent"] == r["parent"] for q,r in
              zip(summary["scenes"],report["scenes"],strict=True)), "pilot result changed")
    groups = {}
    for scene in summary["scenes"]:
        key = ("both" if scene["parent"]["flip"] else "base_only") if scene["base"]["flip"] else (
            "parent_only" if scene["parent"]["flip"] else "neither")
        groups.setdefault(key,[]).append(scene["scene"])
    result = dict(scope="Diagnostic only. No base answer can trigger training or change the screen.",
                  script=sha(Path(__file__)),pilot=sha(root/"scores/pilot.json"),
                  run=run,flip_overlap=groups,**summary)
    archive(root/"scores",{"base.json":encode(result),"base.jsonl":lines(rows)},replay)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    print(compare(args.root,args.replay)["flip_overlap"])
