"""One exact half-and-half sum of two Qwen3-VL attention LoRA updates, on CPU."""
import argparse
from hashlib import sha256
import math
from pathlib import Path
import re

from train_origin_v13 import DAY, V12, check, development, encode, load, sha

CONFIG, WEIGHTS = "adapter_config.json", "adapter_model.safetensors"
SOURCE = DAY/"strength/original.json"
CONFIG_SHA = "15a6cfd0ded4ecd7500b1aa0ea0b12464a80a4d7acbc718a688c60fe6489fa40"
LEFT = V12/"train/both/train-receipt.json"
PROJECTIONS = {"q_proj":2048,"k_proj":1024,"v_proj":1024,"o_proj":2048}


def config(rank):
    # Exact source file fixes the model, target modules, no DoRA/rsLoRA, bias, or pattern overrides.
    check(sha(SOURCE)==CONFIG_SHA and rank in (8,16), "unsupported LoRA configuration")
    return dict(load(SOURCE), r=rank, lora_alpha=2*rank)


def layout(rank):
    shapes = {}
    for layer in range(28):
        for proj,width in PROJECTIONS.items():
            prefix = f"base_model.model.model.language_model.layers.{layer}.self_attn.{proj}."
            shapes[prefix+"lora_A.weight"] = (rank,2048)
            shapes[prefix+"lora_B.weight"] = (width,rank)
    return shapes


def sources(root):
    from score_origin_v13 import seen
    decision = development(root,True)  # rechecks both receipts, same schedule, and the actual dev answers
    check(decision["may_check_transfer"] is False, "restart passed; midpoint disabled")
    check(seen(root,True)["may_blend"], "no complementary successes; midpoint disabled")
    right = root/"train/restart/train-receipt.json"
    artifacts = [load(path)["artifact_sha256"] for path in (LEFT,right)]
    check(all(a[CONFIG]==CONFIG_SHA for a in artifacts) and artifacts[0][WEIGHTS]!=artifacts[1][WEIGHTS],
          "unexpected endpoints")
    return dict(development=sha(root/"scores/dev.json"),seen=sha(root/"scores/seen.json"),
                receipts=[sha(LEFT),sha(right)],adapters=artifacts)


def metadata(source, digest, error):
    check(re.fullmatch("[0-9a-f]{64}",digest) and all(digest!=a[WEIGHTS] for a in source["adapters"]),
          "invalid midpoint digest")
    check(type(error) is float and math.isfinite(error) and 0<=error<=1e-12, "delta verification failed")
    return dict(scope="Equal effective deltas. Doubled rank. No resumed training.",inputs=source,
                wrapper=sha(Path(__file__)),coefficients=[0.5,0.5],rank=16,alpha=32,projections=len(layout(16))//2,
                parameters=sum(math.prod(v) for v in layout(16).values()),max_abs_delta_error=error,
                artifact_sha256={CONFIG:sha256(encode(config(16))).hexdigest(),WEIGHTS:digest})


def replay(root):
    """Recheck archive metadata without claiming to recompute missing weight bytes."""
    receipt = root/"blend/receipt.json"
    row = load(receipt)
    result = metadata(sources(root),row["artifact_sha256"][WEIGHTS],row["max_abs_delta_error"])
    check(receipt.read_bytes()==encode(result),"changed midpoint receipt")
    return result


def tensors(folder, rank, expected):
    import torch
    from safetensors.torch import load_file

    check(all(sha(folder/name)==expected[name] for name in (CONFIG,WEIGHTS)), "adapter hash mismatch")
    check(load(folder/CONFIG)==config(rank),"incompatible PEFT configuration")
    state = load_file(folder/WEIGHTS,device="cpu")
    shapes = layout(rank)
    check(state.keys()==shapes.keys(),"unexpected adapter keys")
    for k,x in state.items():
        check(x.dtype==torch.float32 and tuple(x.shape)==shapes[k] and torch.isfinite(x).all().item(),
              "unexpected adapter tensor: "+k)
    return state


def midpoint(a,b,c,d):
    import torch
    # (32 / 16) [B1/2 B2/2] [A1 ; A2] = (2 B1 A1 + 2 B2 A2) / 2
    return torch.cat((a,c),dim=0), torch.cat((b,d),dim=1)*0.5


def blend(root,left,right):
    source = sources(root)
    folder = root/"blend/adapter"
    check(not folder.parent.exists(),"choose a root without prior blend output")
    import torch
    from safetensors.torch import save_file

    a,b = [tensors(path,8,hashes) for path,hashes in zip((left,right),source["adapters"],strict=True)]
    pairs = [(key,key.replace("lora_A","lora_B")) for key in a if key.endswith("lora_A.weight")]
    merged = {}
    for x,y in pairs:
        merged[x],merged[y] = midpoint(a[x],a[y],b[x],b[y])
    folder.mkdir(parents=True,exist_ok=False)
    (folder/CONFIG).write_bytes(encode(config(16)))
    save_file(merged,folder/WEIGHTS,metadata={"format":"pt"})
    hashes = {k:sha(folder/k) for k in (CONFIG,WEIGHTS)}
    output = tensors(folder,16,hashes)
    check(all(torch.equal(output[k],v) for k,v in merged.items()),"serialized factors changed")
    errors = []
    for x,y in pairs:
        target = a[y].double()@a[x].double() + b[y].double()@b[x].double()
        actual = 2*(output[y].double()@output[x].double())
        errors.append((actual-target).abs().max().item())
    record = metadata(source,hashes[WEIGHTS],max(errors))
    check(record["artifact_sha256"]==hashes,"output hash mismatch")
    with (folder.parent/"receipt.json").open("xb") as out:
        out.write(encode(record))
    return replay(root)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--left",type=Path)
    parser.add_argument("--right",type=Path)
    parser.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.replay and not (args.left or args.right):
        result = replay(args.root)
    elif not args.replay and args.left and args.right:
        result = blend(args.root,args.left,args.right)
    else:
        parser.error("use --left PATH --right PATH, or --replay alone")
    print("Midpoint:",result["artifact_sha256"],"Max delta error:",result["max_abs_delta_error"])
