"""Generate development replies offline. Only the question string enters the model."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

REV = "cdbee75f17c01a7cc42f958dc650907174af0554"
BASE = Path(__file__).resolve().parent
SYSTEM = """你是产线分析员。只能用一张 SQLite 表 downtime(line TEXT, cause TEXT, start_min INTEGER, end_min INTEGER)。
一行是一次产线停机。line 只可能是 A、B、C、D。cause 只可能是机械故障、换型调整、等待物料、点检、电气故障。
时间是 Unix 整数分钟。end_min 为 NULL 代表尚未结束。固定本周是 UTC+8 的 2026-12-21 00:00 到 2026-12-28 00:00，左闭右开。SQLite 已绑定 :lo=29963040、:hi=29973120 两个整数参数，可直接在 SQL 使用。一天 1440 分钟。
只统计与所问窗口有正时长交集的事件，按相交事件计次，时长仅计窗口内的部分。按用户要求返回列与排序。
如果问题明确且表中数据足够，只输出一条 SQLite 只读 SELECT 查询，允许 WITH，不要代码围栏或解释。
若需要用户澄清，输出 CLARIFY 加一个具体追问。若缺少数据，输出 REFUSE 并说明缺哪一项数据。"""
HINT = """
对任意目标窗口 [L,R)，用实际分钟表达式替换 L 和 R。相交条件用 start_min < R AND (end_min IS NULL OR end_min > L)，窗口内的单次分钟数用 MIN(COALESCE(end_min,R),R)-MAX(start_min,L)。"""
PROMPTS = {"direct": SYSTEM, "hint": SYSTEM + HINT}
VIEW = SYSTEM.replace(
    "表 downtime(line TEXT, cause TEXT, start_min INTEGER, end_min INTEGER)。",
    "视图 weekly(line TEXT, cause TEXT, start_min INTEGER, end_min INTEGER, "
    "active_from INTEGER, active_to INTEGER, minutes INTEGER)。"
    "视图只含与本周相交的记录，每行一次。原始起止保留在 start_min、end_min。"
    "active_from 和 active_to 是已裁至本周的非空起止分钟，minutes 是该事件在本周内的分钟数。"
    "整周问题直接使用视图，无需再做周过滤。若问更短区间，请在已裁切区间上继续取交集。"
)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    from build_dev import questions

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--view", action="store_true", help="run the additional weekly view diagnostic")
    args = parser.parse_args()
    prompts = {"view": VIEW} if args.view else PROMPTS
    log = args.out / ("view_run.json" if args.view else "run.json")
    if args.snapshot.name != REV or not torch.cuda.is_available():
        parser.error("Use the pinned Qwen3-4B-Instruct-2507 snapshot on CUDA.")
    if log.exists() or any((args.out / (k + ".jsonl")).exists() for k in prompts):
        parser.error("Use a new output directory or an arm not yet run.")
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = [(q["id"], q["question"]) for q in questions()]
    assert len(tasks) == 24 and len(set(i for i, _ in tasks)) == 24
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.snapshot, local_files_only=True, device_map={"": 0}, dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval()
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    cfg = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=320,
                           eos_token_id=eos, pad_token_id=tokenizer.pad_token_id)
    batch_size = 4
    info = dict(model="Qwen/Qwen3-4B-Instruct-2507", revision=REV, dtype="bfloat16", quantized=False,
                device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                python=platform.python_version(), transformers=transformers.__version__,
                batch_size=batch_size, attention="sdpa", max_new_tokens=cfg.max_new_tokens,
                do_sample=False, eos=sorted(stops), padding_side=tokenizer.padding_side,
                prompts=prompts, questions_sha256=sha(json.dumps(tasks, ensure_ascii=False).encode()))
    log.write_bytes((json.dumps(info, ensure_ascii=False, indent=2) + "\n").encode())
    with torch.inference_mode():
        for arm, system in prompts.items():
            with (args.out / (arm + ".jsonl")).open("x", encoding="utf8", newline="\n") as out:
                for i in range(0, len(tasks), batch_size):
                    batch = tasks[i:i + batch_size]
                    inputs = [tokenizer.apply_chat_template(
                        [{"role": "system", "content": system}, {"role": "user", "content": q}],
                        tokenize=False, add_generation_prompt=True) for _, q in batch]
                    x = tokenizer(inputs, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
                    y = model.generate(**x, generation_config=cfg, use_model_defaults=False)
                    for (uid, _), prompt, seq in zip(batch, inputs, y[:, x.input_ids.shape[1]:].tolist(), strict=True):
                        n = next((k for k, token in enumerate(seq) if token in stops), len(seq))
                        reply = tokenizer.decode(seq[:n], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                        record = dict(id=uid, prompt_sha256=sha(prompt.encode()), raw=reply, tokens=n,
                                      stop="eos" if n < len(seq) else "length")
                        print(json.dumps(record, ensure_ascii=False), file=out, flush=True)
                    print(arm, i + len(batch), "/", len(tasks), flush=True)


if __name__ == "__main__":
    main()
