"""Post-hoc rigid layout controls for the same v18 moving-endpoint prompts."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path

from build_point_v18 import check, encode, lines, read, sha, verify

SHIFTS = {"right":(8,0), "down":(0,8)}


def translated(image, layout, background):
    from PIL import Image

    check(image.mode=="RGB", "expected RGB")
    dx,dy = SHIFTS[layout]
    result = Image.new("RGB",image.size,background)
    result.paste(image,(dx,dy))
    restored = Image.new("RGB",image.size,background)
    restored.paste(result,(-dx,-dy))
    check(restored.tobytes()==image.tobytes(), "translation would clip image content")
    check(result.tobytes()!=image.tobytes(), "empty translation")
    return result


def design(probe):
    sources = [q for q in probe if q["role"]==q["moving"]]
    expected = {(i,d) for i in range(1,17) for d in (0,1,5)}
    check(len(sources)==48 and {(q["scene"],q["offset"]) for q in sources}==expected,
          "moving endpoint grid")
    rows = []
    for q in sources:
        check(q["task"]=="read" and not q["value_labels"], "expected unlabelled read")
        for layout in SHIFTS:
            key = q["case_id"].replace("-probe-",f"-layout-{layout}-")
            check(key!=q["case_id"],"missing probe namespace")
            row = dict(q,source_id=q["case_id"],layout=layout,case_id=key,image_path=f"images/{key}.png")
            row.pop("image_sha256")
            rows.append(row)
    check(len({q["case_id"] for q in rows})==96,"duplicate IDs")
    return rows


def shifted_files(source, rows, probe):
    from PIL import Image
    from build_difference_v3 import GEOMETRY

    size,_,bg,_ = GEOMETRY["train"]
    by_id = {q["case_id"]:q for q in probe}
    for q in rows:
        original = by_id[q["source_id"]]
        with Image.open(source/original["image_path"]) as image:
            check(image.size==size and image.format=="PNG", "source layout")
            moved = translated(image,q["layout"],bg)
            buf = BytesIO()
            moved.save(buf,format="PNG")
            # Check encoded pixels, including all four margins.
            buf.seek(0)
            with Image.open(buf) as saved:
                check(saved.mode=="RGB" and saved.size==size and saved.tobytes()==moved.tobytes(),
                      "encoded RGB drift")
            yield q["image_path"],buf.getvalue()


def dataset(root, replay=False, render=False):
    check(not (render and replay), "choose render or replay")
    source = root/"data"
    arms,info = verify(source,images=not replay)
    rows = design(arms["probe"])
    folder = root/"layout/data"
    manifest = folder/"manifest.jsonl"
    if render:
        check(not folder.exists(), "expected fresh layout directory")
        # Check every inverse before writing a partial set of fixtures.
        images = dict(shifted_files(source,rows,arms["probe"]))
        for q in rows:
            q["image_sha256"] = hashlib.sha256(images[q["image_path"]]).hexdigest()
    else:
        for q,saved in zip(rows,read(manifest),strict=True):
            q["image_sha256"] = saved["image_sha256"]
    digests = {q["image_sha256"] for q in rows}
    originals = {q["image_sha256"] for group in arms.values() for q in group}
    check(len(digests)==96 and not digests & originals,"repeated layout image")
    if render:
        (folder/"images").mkdir(parents=True,exist_ok=False)
        for name,data in images.items():
            (folder/name).write_bytes(data)
        manifest.write_bytes(lines(rows))
    check(manifest.read_bytes()==lines(rows),"layout manifest drift")
    if not replay:
        for q in rows:
            check(sha(folder/q["image_path"])==q["image_sha256"],"layout image drift")
    meta = dict(script=sha(Path(__file__)),source=info["manifests"]["probe"],manifest=sha(manifest),
                shifts_px=SHIFTS,verified_inverse_rgb=len(rows))
    audit = folder/"audit.json"
    if render:
        audit.write_bytes(encode(meta))
    check(audit.read_bytes()==encode(meta),"layout audit drift")
    return manifest,rows


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--render",action="store_true")
    mode.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    manifest,rows = dataset(args.root,replay=args.replay,render=args.render)
    print("layout",len(rows),sha(manifest))
