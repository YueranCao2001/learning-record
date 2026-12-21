"""Verify image hashes and the local tokenizer input geometry, without loading weights."""
from pathlib import Path
import argparse
import hashlib
import json


def measure(root,snapshot):
    import run_baseline as runner
    from PIL import Image
    from transformers import AutoProcessor
    manifest = root/"transfer/data/combined.jsonl"
    def digest(file):
        return hashlib.sha256(file.read_bytes()).hexdigest()
    if digest(manifest)!="04f272d51e1f1a810269dcf31b9eb9ce543cdf51a0fa63af63e580afc153f5eb":
        raise ValueError("not the fixed v63 transfer set")
    processor=AutoProcessor.from_pretrained(snapshot,local_files_only=True)
    images=set()
    records={}
    for q,path in runner.read_cases(manifest):
        message=[{"role":"system","content":[{"type":"text","text":runner.SYSTEM_PROMPT}]},
                 {"role":"user","content":[{"type":"image"},{"type":"text","text":q["question"]}]}]
        prompt=processor.apply_chat_template(message,tokenize=False,add_generation_prompt=True)
        with Image.open(path) as img:
            if img.size!=(752,508):
                raise ValueError("canvas mismatch")
            inputs=processor(text=[prompt],images=[img.convert("RGB")],return_tensors="pt")
        grid=inputs["image_grid_thw"][0].tolist()
        if grid!=[1,32,48]:
            raise ValueError("grid mismatch")
        images.add(q["image_sha256"])
        records[q["case_id"]]=inputs.input_ids.shape[1]
    if len(records)!=192 or len(images)!=32:
        raise ValueError("incomplete panel")
    result=dict(manifest=digest(manifest),runner=digest(Path(runner.__file__)),
                script=digest(Path(__file__)),revision=snapshot.name,canvas=[752,508],
                grid=[1,32,48],images=len(images),lengths=records)
    raw=(json.dumps(result,ensure_ascii=False,indent=1)+"\n").encode("utf8")
    dest=root/"transfer/grid.json"
    if dest.exists():
        if dest.read_bytes()!=raw:
            raise ValueError("mismatched processor record")
    else:
        dest.write_bytes(raw)
    print("images, cases, grid, digest",len(images),len(records),grid,digest(dest))


if __name__=="__main__":
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--model-snapshot",required=True,type=Path)
    args=parser.parse_args()
    measure(args.root,args.model_snapshot.resolve())
