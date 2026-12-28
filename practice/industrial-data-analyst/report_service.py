"""A narrow reporting interface for a fixed synthetic week. Does not accept SQL."""
import argparse
import json
import re
import unicodedata
from pathlib import Path

from generate_tools import BASE, REV, encode
from scope_policy import scoped
from sql_runtime import ReadOnlyDB
from tool_agent import decode

# Normalize unambiguous serial coordination, e.g. "C 和 D 两条线" -> "C线、D线".
SERIES = re.compile(r"(?<![A-Za-z])([A-D](?:[和与及、,][A-D]){1,3})([二两三四234]?)条(?:产)?线")
SIZES = {"两": 2, "二": 2, "三": 3, "四": 4, "2": 2, "3": 3, "4": 4}


def series(match):
    lines = re.findall(r"[A-D]", match[1])
    if len(set(lines)) != SIZES.get(match[2], len(lines)):
        raise ValueError("inconsistent line count")
    return "、".join(line+"线" for line in lines)


def message(action, field, text):
    return {"action": action, "args": {"slot" if action == "clarify" else "field": field},
            "message": text}


def answer(db, question, reply):
    """Only a valid report call may reach the compiler. Never promote a denial to a query."""
    try:
        name, args = decode(reply["raw"], reply["stop"])
    except (ValueError, RecursionError):
        return scoped(db, question, reply)
    if name == "deny_write":
        return scoped(db, question, reply)
    text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", question))
    if re.search(r"报废|废品|不合格件", text):
        return message("refuse", "scrap", "缺少分产线的报废件数及报废发生时间，无法计算报废量。")
    if re.search(r"到场|抵达|响应时[间长]", text):
        return message("refuse", "response", "缺少每次告警发出时间与对应的维修人员到场时间，无法计算响应时长。")
    if re.search(r"合[并成]|归并|连成一次", text) and re.search(r"相隔|间隔|相邻|连续", text):
        if not re.search(r"\d+(?:分钟|小时)", text):
            return message("clarify", "gap", "两次停机间隔多少分钟以内要合并？恰好等于阈值时是否合并？")
        return message("refuse", "merge", "当前工具只按原始事件计次，尚不支持按时间间隔合并。")
    if re.search(r"分[为成]?[一二两三四几\d]+组|每组|各组", text):
        if not re.search(r"[A-D](?:线|[、,和])", text):
            return message("clarify", "partition", "各组分别包含哪些产线？请列出成员或分组规则。")
        return message("refuse", "partition", "当前报表支持按单条产线或原因分组，暂不支持自定义分组。")
    if name != "report":
        return scoped(db, question, reply)
    edits = []
    try:
        expanded = SERIES.sub(series, text)
    except ValueError:
        return message("clarify", "lines", "给出的产线数与名称不一致，请确认产线范围。")
    if expanded != text:
        edits.append("expand_line_list")
    # A request for the complete list has no user-specified top-k. Only remove
    # a spurious zero cap for this case. The DB's row limit always stays on.
    if (args.get("limit") == 0 and re.search(r"去重|不重复|全部名单", expanded)
            and not re.search(r"排名|名次|最多|最少|第|前|限制|取[一二两三四五六七八九十\d]", expanded)):
        normalized = dict(args)
        del normalized["limit"]
        call = json.dumps({"name": name, "arguments": normalized}, ensure_ascii=False)
        reply = {**reply, "raw": "<tool_call>"+call+"</tool_call>"}
        edits.append("remove_unrequested_zero_cap")
    result = scoped(db, expanded, reply)
    if edits:
        result["normalizations"] = edits
    return result


def infer(snapshot, question):
    """Single local request with the frozen model. Uses a local snapshot only."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    if snapshot.name != REV or not torch.cuda.is_available():
        raise ValueError("expected a local pinned Qwen3-4B-Instruct-2507 snapshot and CUDA")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, padding_side="left")
    prompt = encode(tokenizer, question)
    x = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    cfg = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=320,
                           eos_token_id=eos, pad_token_id=tokenizer.pad_token_id)
    with torch.inference_mode():
        y = model.generate(**x, generation_config=cfg, use_model_defaults=False)
    tokens = y[0, x.input_ids.shape[1]:].tolist()
    n = next((k for k, tid in enumerate(tokens) if tid in stops), len(tokens))
    return {"raw": tokenizer.decode(tokens[:n], skip_special_tokens=False, clean_up_tokenization_spaces=False),
            "stop": "eos" if n < len(tokens) else "length"}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("question")
    args = cli.parse_args()
    if not 1 <= len(args.question.strip()) <= 500:
        cli.error("please enter 1 to 500 characters")
    reply = infer(args.snapshot, args.question)
    with ReadOnlyDB(json.loads((BASE / "data/dev_events.json").read_text(encoding="utf-8"))) as db:
        result = answer(db, args.question, reply)
        print(json.dumps({"question": args.question, "model": reply, "result": result,
                          "executions": db.executions}, ensure_ascii=False, indent=2))
