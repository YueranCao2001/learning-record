"""One CPU-only signed sum of LoRA updates after v24 guard fails development."""
import argparse
from hashlib import sha256
import math
from pathlib import Path
import re

from blend_origin_v13 import CONFIG, CONFIG_SHA, WEIGHTS, config, layout, tensors
from score_response_v4 import P, V3, archive, check, encode, load, screen, sha
import train_guard_v24 as previous
from train_triad_v23 import V21, parameter_digest

ARM = "residual"
PLAN = P/"residual-plan-v25.json"
COEFFICIENTS = {"parent":1, "guard":1, "plain":-1}
RANK, ALPHA = 24, 48
PINS = {
    "residual-plan-v25.json":"5b473fa3be49d297c8eed7c5f024c9edb5c912b0b473f3b7ac55451b852ccef4",
    "guard-plan-v24.json":"ef19eba1f2b7c021c6cdef2f05f976f1c8ca2bb9810d59c90190677fea2cd28e",
    "blend_origin_v13.py":"a30ce8341904b83d32c70fa6c13e21d2bfc2aadd662be8111b07c91014dc28ec",
    "train_guard_v24.py":"6e085d4a29f0c1d78aae422ff4af3d0cddacc58d1ebee944667e058777b7dcb3",
    "train_triad_v23.py":"c633c51c831a1e73ad9c725ef21e4bfa32940e6021e3c80639d693193fdf0a6b",
    "score_response_v4.py":"029f44fbf45ef9fe71bc5571950d2ff96b5a948e90ad9508c206261ab42b0f04",
    "response-plan-v4.json":"d5f67d7f6baaa5a1322cd944d07087a52fc5c54785c173405305c4ca16b878e2",
}
WEIGHT_PINS = {
    "parent":"c7a9f3fc687a7091425cceda0e6cf4ec69c76e21041b05eb6f4fd9506b4f7c8a",
    "guard":"e710875e305783e3ebc3321d3afa37df5e9198b9efba705a1b9b626ed442ca55",
    "plain":"fe4f03e437e41862d852790735b9e3366cd0dbce17d4c82b7e60d57a7b879757",
}


def inputs(root):
    old = root.parent/"guard-v24"
    for name,digest in PINS.items():
        check(sha(P/name)==digest, "dependency drift: "+name)
    plan = load(previous.PLAN)
    design = load(PLAN)
    pins = design["checksums"]
    dev = previous.development(old,True)
    check(dev["candidate"]=="guard" and dev["may_check_transfer"] is False,
          "residual disabled unless guard failed development")
    check(dev["plan"]==PINS["guard-plan-v24.json"]==pins["source_plan"] and
          sha(old/"scores/dev.json")==pins["source_development"] and
          encode(dev)==(old/"scores/dev.json").read_bytes(), "v24 development drift")
    adapters = {m:{CONFIG:CONFIG_SHA, WEIGHTS:h} for m,h in WEIGHT_PINS.items()}
    check(design["candidate"]==ARM and dev["adapters"]==adapters==pins["sources"] and
          plan["parent"]==adapters["parent"], "unexpected input weights")
    receipts = {"parent":V21/"variants/late/receipt.json",
                **{m:old/"train"/m/"train-receipt.json" for m in ("plain","guard")}}
    records = {m:load(f) for m,f in receipts.items()}
    check(all(r["artifact_sha256"]==adapters[m] for m,r in records.items()), "receipt mismatch")
    parameters = {m:r["parameter_sha256_after"] for m,r in records.items() if m!="parent"}
    parameters["parent"] = plan["parent_parameters"]
    return dict(dependencies=PINS, development=sha(old/"scores/dev.json"),
                receipts={m:sha(f) for m,f in receipts.items()}, adapters=adapters, parameters=parameters)


def metadata(source, digest, error):
    check(re.fullmatch("[0-9a-f]{64}",digest) and digest not in WEIGHT_PINS.values(), "residual digest")
    check(type(error) is float and math.isfinite(error) and 0<=error<=1e-12, "effective update mismatch")
    shapes = layout(RANK)
    output = dict(config(8),r=RANK,lora_alpha=ALPHA)
    return dict(candidate=ARM, plan=sha(PLAN), wrapper=sha(Path(__file__)), inputs=source, coefficients=COEFFICIENTS,
                rank=RANK, alpha=ALPHA, projections=len(shapes)//2,
                parameters=sum(math.prod(shape) for shape in shapes.values()),
                verification="CPU float64 effective deltas after reloading float32 factors.",
                max_abs_delta_error=error,
                artifact_sha256={CONFIG:sha256(encode(output)).hexdigest(), WEIGHTS:digest})


def combine(factors):
    """Concatenate factors, never multiply a sum of B matrices by a sum of A matrices."""
    import torch
    check(factors.keys()==COEFFICIENTS.keys(),"expected three factors")
    a = torch.cat([factors[k][0] for k in COEFFICIENTS],dim=0)
    b = torch.cat([factors[k][1]*sign for k,sign in COEFFICIENTS.items()],dim=1)
    return a,b


def error(factors,a,b):
    def effective(pair):
        left,right = pair
        return 2*(right.double()@left.double())
    target = effective(factors["parent"])+effective(factors["guard"])-effective(factors["plain"])
    actual = (ALPHA/RANK)*(b.double()@a.double())
    diff = (actual-target).abs().max().item()
    check(math.isfinite(diff) and diff<=1e-12, "effective update mismatch")
    return diff


def prepare(root,parent):
    source = inputs(root)
    old = root.parent/"guard-v24"
    out = root/"train"/ARM
    dest = out/"adapter"
    check(not out.exists(), "residual already exists")
    import torch
    from safetensors.torch import load_file, save_file

    folders = dict(parent=parent,guard=old/"train/guard/adapter",plain=old/"train/plain/adapter")
    states = {}
    for name,folder in folders.items():
        states[name] = tensors(folder,8,source["adapters"][name])
        check(parameter_digest(folder/WEIGHTS)==source["parameters"][name], "parameter drift: "+name)
    pairs = [(k,k.replace("lora_A","lora_B")) for k in layout(8) if k.endswith("lora_A.weight")]
    check(len(pairs)==112,"incomplete input layout")

    def factors(x,y):
        return {m:(state[x],state[y]) for m,state in states.items()}

    merged = {}
    for x,y in pairs:
        merged[x],merged[y] = combine(factors(x,y))
    dest.mkdir(parents=True,exist_ok=False)
    (dest/CONFIG).write_bytes(encode(dict(config(8),r=RANK,lora_alpha=ALPHA)))
    save_file(merged,str(dest/WEIGHTS),metadata={"format":"pt"})
    saved = load_file(str(dest/WEIGHTS),device="cpu")
    shapes = layout(RANK)
    check(saved.keys()==shapes.keys() and all(z.dtype==torch.float32 and tuple(z.shape)==shapes[k]
          and torch.equal(z,merged[k]) for k,z in saved.items()), "serialized factors changed")
    worst = max(error(factors(x,y),saved[x],saved[y]) for x,y in pairs)
    result = metadata(source,sha(dest/WEIGHTS),worst)
    check(result["artifact_sha256"][CONFIG]==sha(dest/CONFIG), "configuration mismatch")
    archive(out,{"receipt.json":encode(result)},False)
    return result


def receipt(root,replay):
    """Archive replay verifies provenance. Numeric verification runs when producing weights."""
    source = inputs(root)
    folder = root/"train"/ARM
    path = folder/"receipt.json"
    row = load(path)
    result = metadata(source,row["artifact_sha256"][WEIGHTS],row["max_abs_delta_error"])
    check(path.read_bytes()==encode(result), "changed residual receipt")
    if not replay or (folder/"adapter").exists():
        for k,digest in result["artifact_sha256"].items():
            check(sha(folder/"adapter"/k)==digest, "residual artifact changed")
    return result


def development(root,replay):
    info = receipt(root,replay)
    source = info["inputs"]
    old = root.parent/"guard-v24"
    paths = dict(base=V3/"dev/base",parent=V21/"dev/late",plain=old/"dev/plain",
                 guard=old/"dev/guard",residual=root/"dev"/ARM)
    adapters = {m:source["adapters"][m] for m in ("parent","plain","guard")}
    adapters[ARM] = info["artifact_sha256"]
    settings = load(P/"response-plan-v4.json")
    result,paired = screen(paths,adapters,settings)
    only,_ = screen({k:paths[k] for k in ("base",ARM)},{ARM:adapters[ARM]},settings)
    result.pop("selected")
    result["original"].pop("selected",None)
    checks = result["original"]["checks"][ARM]
    protection = result["protection"]
    eligible = (len(checks["changes"])==7 and all(t["passed"] is True for t in checks["changes"].values())
                and checks["eligible"] is True and protection[ARM]["schema"]>=23
                and protection[ARM]["highest"]>=protection["base"]["highest"])
    check(eligible==(only["selected"]==ARM), "candidate decision mismatch")
    result.update(candidate=ARM,adapters=adapters,plan=info["plan"],coefficients=COEFFICIENTS,
                  receipts={**source["receipts"], ARM:sha(root/"train"/ARM/"receipt.json")},
                  may_check_transfer=eligible)
    archive(root/"scores",{"dev.json":encode(result),"dev.jsonl":paired},replay)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--parent",type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare",action="store_true")
    mode.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    if args.prepare and args.parent:
        result = prepare(args.root,args.parent)
        print("CPU maximum absolute difference",result["max_abs_delta_error"],result["artifact_sha256"])
    elif not args.prepare and not args.parent:
        result = development(args.root,args.replay)
        tests = result["original"]["checks"][ARM]["changes"]
        print(ARM,sum(t["passed"] for t in tests.values()),"/7",result["protection"][ARM])
        print("Transfer allowed",result["may_check_transfer"])
    else:
        parser.error("use --prepare --parent PATH together, or neither")
