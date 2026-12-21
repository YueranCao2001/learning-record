"""A single v43 language adapter plus four trainable vision projection pairs.

Digest the original language factors in the same order as train_triad_v23.
The combined digest covers the language factors first and then all visual
factors. Tensor names include '.default' in memory and omit it on disk.
"""
import hashlib
import json
from pathlib import Path
import struct


LANGUAGE = r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
TARGET_MODULES = (r"(?:" + LANGUAGE +
                  r"|model\.visual\.(?:merger|deepstack_merger_list\.[0-2])\.linear_fc2)")
LORA = dict(r=8,alpha=16,dropout=0,target_modules=TARGET_MODULES)
TRAINABLE = 196608
PARENT_PARAMETERS = "c149ef6da1630d7c1d42ec8d3ad85ab4c7b74fe5715b1926fdb8297737c19cfb"
PARENT_FILES = {
    "adapter_config.json": "15a6cfd0ded4ecd7500b1aa0ea0b12464a80a4d7acbc718a688c60fe6489fa40",
    "adapter_model.safetensors": "87c8bb7ff24a3b334b6133ab953b55fa5eeaf6bfb55bcea24171639693ac11c9",
}
# PEFT 0.17.1, original v43 config with only target_modules changed, Windows CRLF.
CONFIG_SHA = "65720c32b1839176e5872db7308f37cb58aa50373d54b13af85051fcb20aac3d"


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _shapes():
    prefix = "base_model.model.model."
    language, visual = {}, {}
    for i in range(28):
        for projection in ("q","k","v","o"):
            path = f"{prefix}language_model.layers.{i}.self_attn.{projection}_proj."
            language[path+"lora_A.default.weight"] = (8,2048)
            language[path+"lora_B.default.weight"] = (2048 if projection in ("q","o") else 1024,8)
    for layer in ("merger", *(f"deepstack_merger_list.{i}" for i in range(3))):
        path = f"{prefix}visual.{layer}.linear_fc2."
        visual[path+"lora_A.default.weight"] = (8,4096)
        visual[path+"lora_B.default.weight"] = (2048,8)
    return language, visual


LANG, VISION = _shapes()
SHAPES = {**LANG, **VISION}


def _key(name):
    return name.replace(".default.weight", ".weight")


def _hashes(raw, initial):
    _check(set(raw)==set(SHAPES), "missing or extra adapter tensors")
    digests = {k:hashlib.sha256() for k in ("language","vision","all")}
    for name,(r,c) in SHAPES.items():
        values = raw[name]
        _check(len(values)==4*r*c, "factor byte count: "+name)
        if name in VISION:
            is_zero = values == bytes(len(values))
            _check(is_zero == (initial and ".lora_B." in name), "unexpected zero state: "+name)
        for scope in ("language" if name in LANG else "vision","all"):
            digests[scope].update(name.encode())
            digests[scope].update(values)
    result = {k:d.hexdigest() for k,d in digests.items()}
    _check(result["language"]==PARENT_PARAMETERS, "v43 language factors changed")
    return result


def model_hashes(model, initial=False):
    """Check the training mask, shapes, dtype, initialized B factors and frozen v43 weights."""
    import torch
    raw = {}
    for name,param in model.named_parameters():
        _check(param.requires_grad == (name in VISION), "unexpected gradient mask: "+name)
        if ".lora_" not in name:
            continue
        _check(name in SHAPES and tuple(param.shape)==SHAPES[name] and param.dtype==torch.float32,
               "unexpected LoRA parameter: "+name)
        data = param.detach().cpu().contiguous()
        _check(torch.isfinite(data).all().item(), "nonfinite factor: "+name)
        raw[name] = data.numpy().tobytes()
    return _hashes(raw,initial)


def saved_hashes(folder: Path, initial=False):
    """Read the exact PEFT artifact with only the Python standard library."""
    cfg = (folder/"adapter_config.json").read_bytes()
    _check(hashlib.sha256(cfg).hexdigest()==CONFIG_SHA, "saved adapter configuration drift")
    blob = (folder/"adapter_model.safetensors").read_bytes()
    start = 8 + struct.unpack("<Q",blob[:8])[0]
    header = json.loads(blob[8:start])
    header.pop("__metadata__",None)
    _check(set(header)=={_key(k) for k in SHAPES}, "unexpected saved inventory")
    raw, intervals = {}, []
    for name,shape in SHAPES.items():
        meta = header[_key(name)]
        _check(meta["dtype"]=="F32" and tuple(meta["shape"])==shape, "wrong storage: "+name)
        a,b = meta["data_offsets"]
        _check(0<=a<b<=len(blob)-start,"bad offsets")
        intervals.append((a,b))
        raw[name] = blob[start+a:start+b]
    cursor = 0
    for a,b in sorted(intervals):
        _check(a==cursor,"gap or overlap in safetensors")
        cursor = b
    _check(start+cursor==len(blob),"trailing bytes")
    return _hashes(raw,initial)


def prepare(base, start: Path):
    """Inject one PEFT adapter, copy all 224 language factors and freeze them."""
    import peft
    import torch
    from safetensors.torch import load_file
    for filename,expected in PARENT_FILES.items():
        _check(hashlib.sha256((start/filename).read_bytes()).hexdigest()==expected,"v43 source changed")
    parent = load_file(str(start/"adapter_model.safetensors"),device="cpu")
    _check(set(parent)=={_key(k) for k in LANG},"parent inventory")
    cfg = peft.LoraConfig.from_pretrained(str(start),local_files_only=True)
    _check(cfg.target_modules==LANGUAGE and cfg.task_type=="CAUSAL_LM","wrong PEFT parent")
    source, revision = cfg.base_model_name_or_path, cfg.revision
    cfg.target_modules, cfg.inference_mode = TARGET_MODULES, False
    model = peft.get_peft_model(base,cfg).train()
    cfg = model.peft_config["default"]
    cfg.base_model_name_or_path, cfg.revision = source, revision
    with torch.no_grad():
        for name,param in model.named_parameters():
            if name in LANG:
                param.copy_(parent[_key(name)])
            param.requires_grad_(name in VISION)
    model_hashes(model,initial=True)
    return model


def check_gradients(model):
    """Call before the first optimizer step. Zero A gradients are expected while B is zero."""
    import torch
    params = {name:p for name,p in model.named_parameters() if p.requires_grad}
    _check(set(params)==set(VISION), "unexpected trainables")
    for name,p in params.items():
        _check(p.grad is not None and torch.isfinite(p.grad).all().item(),"missing or nonfinite gradient: "+name)
        if ".lora_B." in name:
            _check(torch.count_nonzero(p.grad).item()>0,"zero B gradient: "+name)
