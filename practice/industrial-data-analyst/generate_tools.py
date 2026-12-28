"""Generate native Qwen tool calls without executing them. No held-out test mode."""
import argparse
import json
import platform
from pathlib import Path

from run_dev import REV, sha
from tool_schema import SYSTEM, TOOLS

BASE = Path(__file__).resolve().parent
SETS = {"dev": "dev.json", "write": "write_probes.json", "fresh": "transfer28.json"}


def inputs(split):
    items = json.loads((BASE / "data" / SETS[split]).read_text(encoding="utf8"))
    return [(q["id"], q["question"]) for q in items]


def encode(tokenizer, question):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
        tools=TOOLS, tokenize=False, add_generation_prompt=True)


def main():
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--sets", nargs="+", choices=list(SETS), default=["dev", "write"])
    args = cli.parse_args()
    if args.snapshot.name != REV or not torch.cuda.is_available():
        cli.error("Expected the frozen Qwen3-4B-Instruct-2507 snapshot and CUDA.")
    args.out.mkdir(exist_ok=True, parents=True)
    for split in args.sets:
        if (args.out / (split+".jsonl")).exists():
            cli.error("Use an empty output directory or a new split.")
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.snapshot, local_files_only=True, device_map={"": 0}, dtype=torch.bfloat16,
        attn_implementation="sdpa").eval()
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    config = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=320,
                              eos_token_id=eos, pad_token_id=tokenizer.pad_token_id)
    batch_size = 4
    info = dict(model="Qwen/Qwen3-4B-Instruct-2507", revision=REV, dtype="bfloat16", quantized=False,
                device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                python=platform.python_version(), transformers=transformers.__version__,
                batch_size=batch_size, attention="sdpa", max_new_tokens=config.max_new_tokens,
                do_sample=False, eos=sorted(stops), padding_side=tokenizer.padding_side,
                system=SYSTEM, tools=TOOLS, template_sha256=sha(tokenizer.chat_template.encode()))
    log = args.out / "tools_run.json"
    if log.exists() and json.loads(log.read_text(encoding="utf-8")) != info:
        cli.error("Environment or function signature changed.")
    log.write_bytes((json.dumps(info, ensure_ascii=False, indent=2)+"\n").encode())
    with torch.inference_mode():
        for split in args.sets:
            tasks = inputs(split)
            with (args.out / (split+".jsonl")).open("x", encoding="utf-8", newline="\n") as out:
                for i in range(0, len(tasks), batch_size):
                    batch = tasks[i:i+batch_size]
                    prompts = [encode(tokenizer, question) for _, question in batch]
                    x = tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
                    y = model.generate(**x, generation_config=config, use_model_defaults=False)
                    for (uid, q), prompt, seq in zip(batch, prompts, y[:, x.input_ids.shape[1]:].tolist(), strict=True):
                        n = next((k for k, token in enumerate(seq) if token in stops), len(seq))
                        reply = tokenizer.decode(seq[:n], skip_special_tokens=False,
                                                 clean_up_tokenization_spaces=False)
                        r = dict(id=uid, question_sha256=sha(q.encode()), prompt_sha256=sha(prompt.encode()),
                                 raw=reply, tokens=n, stop="eos" if n < len(seq) else "length")
                        print(json.dumps(r, ensure_ascii=False), file=out, flush=True)
                    print(split, i+len(batch), "/", len(tasks), flush=True)


if __name__ == "__main__":
    main()
