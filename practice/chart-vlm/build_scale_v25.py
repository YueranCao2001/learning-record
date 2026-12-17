"""Paired old values at two scales, only after the official v25 failure."""
import argparse
from pathlib import Path

from audit_guard_v24 import PANEL, V23
from transfer_guard_v24 import MANIFEST, P, archive, check, encode, lines, load, read, render_panel, sha

DECISION = "a24d9cba9b88b328be446b8793945b74314275d0ed4e694d19bf6407f3ef513b"
SEEN = "6afc48951b95e3c07c1718f62d5f5ae944c3832f4b76b9775c29cfe81d747857"


def scale(root,font=None):
    score = root/"scores/transfer.json"
    check(sha(score)==DECISION and not load(score)["may_check_reload"] and
          sha(root/"scores/seen.json")==SEEN, "diagnostic locked")
    original = V23/"transfer/data"/MANIFEST
    check(sha(original)==PANEL, "changed v23 cases")
    cases = [q for q in read(original) if not q["value_labels"]]
    check(len(cases)==96 and len({q["image_id"] for q in cases})==16, "expected 16 old axis charts")
    env = load(V23/"transfer/data/audit.json")["environment"]
    folder = root/"scale/data"
    rows = [dict(q,top_tick=10*q["tick_step"],original_case=q["case_id"],
                 image_path=q["image_path"].replace("triangle-v23","scale-v25"),
                 image_id=q["image_id"].replace("triangle-v23","scale-v25"),
                 pair_id=q["pair_id"].replace("triangle-v23","scale-v25"),
                 case_id=q["case_id"].replace("triangle-v23","scale-v25")) for q in cases]
    if font is not None:
        check(not folder.parent.exists(),"do not replace existing images")
        old = root/"scale/rebuild8"
        check(render_panel(old,[dict(q,top_tick=8*q["tick_step"]) for q in cases],font)==env,
              "render environment changed")
        check(all(sha(old/q["image_path"])==q["image_sha256"] for q in cases),"8-tick pixel mismatch")
        check(render_panel(folder,rows,font)==env,"10-tick environment changed")
        images = {q["image_path"]:sha(folder/q["image_path"]) for q in rows}
    else:
        images = {q["image_path"]:q["image_sha256"] for q in read(folder/MANIFEST)}
    check(len(images)==len(set(images.values()))==16, "image coverage")
    for q in rows:
        digest = images[q["image_path"]]
        check(digest!=q["image_sha256"] and len(digest)==64, "not a new chart")
        if (folder/"images").exists():
            check(digest==sha(folder/q["image_path"]), "image drift")
        q["image_sha256"] = digest
    meta = dict(scope="Exploratory scale change on seen v23 charts, never for model selection.",
                source=PANEL,decision=DECISION,seen=SEEN,original_images_verified=16,
                renderer=sha(P/"transfer_guard_v24.py"),script=sha(Path(__file__)),environment=env)
    archive(folder,{MANIFEST:lines(rows),"audit.json":encode(meta)},font is None)
    return cases,rows


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--font",type=Path)
    args = parser.parse_args()
    _,rows = scale(args.root,args.font)
    print("Paired questions",len(rows))
