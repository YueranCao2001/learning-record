"""Freeze one text-only final-norm state before the first answer digit per eligible chart."""
import argparse
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re
import struct

from prefix_triad_v23 import PLAIN
from transfer_layout_v19 import P, REFERENCE, REF_SHA, check, encode, load, sha

DIM = 2048
PREFIX = [515,220,330,9217,788,220]
DIGITS = list(range(15,25))
RECEIPT = P/"results/2026-12-17/digit-v27/train/digit/train-receipt.json"
PARENT_PIN = "faf9161619630b8c6634455a08f0b5cd4a94ec696f5b135ad3d25e24c2756521"


def tasks(result):
    check(result["may_train"] is True,"teacher extraction locked")
    eligible = result["eligible"]
    rows = {q["case_id"]:q for q in result["detail"]}
    check(len(rows)==len(result["detail"])==48 and len(eligible)==len(set(eligible))>0
          and set(eligible)<=rows.keys(),"eligibility mismatch")
    check(eligible==[k for k,q in rows.items() if q["arithmetic"]["status"]=="correct"
                    and q["output"].startswith(PLAIN+str(q["expected"]))],"changed eligibility")
    for k in eligible:
        q = rows[k]
        # Only the original arithmetic wording can reach the text encoder.
        m = re.fullmatch(r"请计算 ([0-9]+) 减去 ([0-9]+) 的结果，单位为([^。<>]+)。",q["question"])
        check(m and m[3]==q["unit"] and type(q["expected"]) is int and q["expected"]==int(m[1])-int(m[2])>0
              and type(q["input_tokens"]) is int and q["input_tokens"]>0,"unexpected arithmetic prompt")
        text = q["output"]
        check(text.startswith(PLAIN+str(q["expected"])+",") and
              json.loads(text)=={"answer":q["expected"],"unit":m[3]},"non-native or incorrect teacher")
    return {k:rows[k] for k in eligible}


def source(root):
    from screen_teacher_v29 import screen
    result = screen(root,True)
    rows = tasks(result)
    check(sha(RECEIPT)==PARENT_PIN and result["parent"]==load(RECEIPT)["artifact_sha256"]
          and sha(REFERENCE)==REF_SHA,"wrong frozen teacher")
    ref = load(REFERENCE)
    meta = dict(parent=result["parent"],eligible=list(rows),parent_receipt=PARENT_PIN,
                screen=sha256(encode(result)).hexdigest(),reference=REF_SHA,
                model_id=ref["model_id"],revision=ref["revision"],weight_sha256=ref["weight_sha256"],
                dimension=DIM,dtype="float32",prefix=PLAIN,prefix_ids=PREFIX,digits=DIGITS,
                layer="model.language_model.norm",image_inputs=0,
                scripts={name:sha(P/(name+".py")) for name in ("profile_teacher_v29","screen_teacher_v29",
                         "run_text_v9","check_operand_text","run_baseline","prefix_triad_v23")})
    return rows,meta


def query(proc,question,system,size):
    # The answer and the teacher's generated continuation are deliberately absent here.
    messages = [{"role":role,"content":[{"type":"text","text":body}]}
                for role,body in (("system",system),("user",question))]
    prompt = proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    original = proc(text=[prompt],return_tensors="pt")
    batch = proc(text=[prompt+PLAIN],return_tensors="pt")
    check(set(original)==set(batch)=={"input_ids","attention_mask"},"non-text input")
    tokens = original["input_ids"][0].tolist()
    check(len(tokens)==size and batch["input_ids"].tolist()==[tokens+PREFIX]
          and batch["attention_mask"].tolist()==[[1]*(size+len(PREFIX))],"prompt or prefix drift")
    ids = lambda s:proc.tokenizer.encode(s,add_special_tokens=False)
    check(ids(PLAIN)==PREFIX and all(ids(str(i))==[digit] and ids(PLAIN+str(i))==PREFIX+[digit]
          for i,digit in enumerate(DIGITS)),"invalid first digit boundary")
    return batch,sha256(encode(tokens+PREFIX)).hexdigest()


def stats(vector):
    values = vector.tolist()
    check(len(values)==DIM and all(math.isfinite(v) for v in values),"invalid teacher state")
    norm = math.sqrt(math.fsum(v*v for v in values))
    check(norm>0,"empty teacher state")
    return dict(sha256=sha256(struct.pack(f"<{DIM}f",*values)).hexdigest(),norm=norm)


def report(rows,meta,records,digest):
    valid = lambda x:isinstance(x,str) and re.fullmatch("[0-9a-f]{64}",x)
    check(list(rows)==list(records) and valid(digest),"teacher cache coverage")
    mismatches = []
    for k,q in rows.items():
        r = records[k]
        first = int(str(q["expected"])[0])
        check(r["input_tokens"]==q["input_tokens"] and r["position"]==q["input_tokens"]+len(PREFIX)-1
              and r["first_digit"]==first and type(r["top"]) is int and 0<=r["top"]<151936
              and r["match"] is (r["top"]==DIGITS[first]) and valid(r["sha256"]) and valid(r["input_sha256"])
              and math.isfinite(r["norm"]) and r["norm"]>0,"teacher profile drift")
        if not r["match"]:
            mismatches.append(k)
    return dict(**meta,records=records,vectors_sha256=digest,mismatches=mismatches,
                matches=len(rows)-len(mismatches))


def measure(root,snapshot,parent):
    rows,meta = source(root)
    folder = root/"teacher"
    path = folder/"vectors.pt"
    check(not path.exists() and not (folder/"profile.json").exists(),"do not overwrite teacher cache")
    with (snapshot/"model.safetensors").open("rb") as handle:
        weights = file_digest(handle,"sha256").hexdigest()
    check(snapshot.name==meta["revision"] and weights==meta["weight_sha256"]
          and all(sha(parent/f)==v for f,v in meta["parent"].items()),"model or adapter mismatch")
    import torch
    import peft
    from safetensors.torch import load_file
    from run_baseline import AutoProcessor, Qwen3VLForConditionalGeneration, SYSTEM_PROMPT
    from run_text_v9 import verify_tensors

    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported() and
          SYSTEM_PROMPT==load(REFERENCE)["generation"]["system_prompt"],"expected BF16 CUDA and fixed prompt")
    proc = AutoProcessor.from_pretrained(snapshot,local_files_only=True)
    base = Qwen3VLForConditionalGeneration.from_pretrained(snapshot,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
    model = peft.PeftModel.from_pretrained(base,parent,local_files_only=True).eval()
    verify_tensors(peft.get_peft_model_state_dict(model,save_embedding_layers=False),
                   load_file(parent/"adapter_model.safetensors"),torch.equal)
    norms,heads,records,vectors = [],[],{},{}
    norm = base.model.language_model.norm.register_forward_hook(
        lambda mod,args,y:norms.append(y[0,-1].detach()))
    head = base.lm_head.register_forward_pre_hook(lambda mod,args:heads.append(args[0][0,-1].detach()))
    try:
        with torch.inference_mode():
            for k,q in rows.items():
                batch,signature = query(proc,q["question"],SYSTEM_PROMPT,q["input_tokens"])
                out = model(**batch.to("cuda:0"),use_cache=False,logits_to_keep=1)
                scores = out.logits[0,-1]
                check(len(norms)==len(heads)==1 and torch.equal(norms[0],heads[0])
                      and torch.isfinite(scores).all().item(),"unexpected language head input")
                vectors[k] = norms.pop().float().cpu().clone()
                heads.clear()
                first = int(str(q["expected"])[0])
                top = scores.argmax().item()
                records[k] = dict(input_tokens=q["input_tokens"],input_sha256=signature,
                                  position=q["input_tokens"]+len(PREFIX)-1,first_digit=first,top=top,
                                  match=top==DIGITS[first],**stats(vectors[k]))
    finally:
        norm.remove()
        head.remove()
    folder.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as f:
        torch.save(vectors,f)
    summary = report(rows,meta,records,sha(path))
    with (folder/"profile.json").open("xb") as f:
        f.write(encode(summary))


def profile(root,replay):
    rows,meta = source(root)
    path = root/"teacher/profile.json"
    info = load(path)
    result = report(rows,meta,info["records"],info["vectors_sha256"])
    check(path.read_bytes()==encode(result),"teacher profile mismatch")
    vectors = path.with_name("vectors.pt")
    if not replay or vectors.exists():
        check(sha(vectors)==result["vectors_sha256"],"teacher cache mismatch")
    return result


def load_targets(root):
    import torch
    info = profile(root,False)
    vectors = torch.load(root/"teacher/vectors.pt",map_location="cpu",weights_only=True)
    check(list(vectors)==info["eligible"],"teacher key mismatch")
    for k,v in vectors.items():
        check(v.shape==(DIM,) and v.dtype==torch.float32 and v.device.type=="cpu" and not v.requires_grad
              and all(info["records"][k][name]==value for name,value in stats(v).items()),"vector drift")
    return vectors


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--model-snapshot",type=Path)
    parser.add_argument("--parent",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.model_snapshot and args.parent and not args.replay:
        measure(args.root,args.model_snapshot.resolve(),args.parent)
        load_targets(args.root)
    elif not args.replay or args.model_snapshot or args.parent:
        parser.error("provide --model-snapshot and --parent for measurement, or --replay")
    result = profile(args.root,args.replay)
    print("Eligible",len(result["eligible"]),"first digit matches",result["matches"],result["mismatches"])
