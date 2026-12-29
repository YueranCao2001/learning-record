"""One offline pass. Only question text is sent to the local model."""
import argparse
import json
import platform
from pathlib import Path

from final_protocol import SYSTEM, CONFIG, tasks as dataset, verify
from holdout_protocol import save
from run_dev import VIEW, sha


def main():
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("--out", type=Path, required=True, help="new directory")
    cli.add_argument("--dev", action="store_true", help="replay the previous diagnostic banks only")
    args = cli.parse_args()
    digest = sha(SYSTEM.encode()) if args.dev else verify()
    p = CONFIG
    if args.snapshot.name != p["revision"] or not torch.cuda.is_available():
        cli.error("expected the pinned local snapshot on CUDA")
    tasks = [(q["id"], q["question"]) for q in dataset(args.dev)]
    args.out.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True, padding_side=p["padding_side"])
    model = AutoModelForCausalLM.from_pretrained(
        args.snapshot, local_files_only=True, device_map={"": 0}, dtype=getattr(torch, p["dtype"]),
        attn_implementation=p["attention"]).eval()
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    config = GenerationConfig(do_sample=p["do_sample"], num_beams=p["num_beams"],
                              max_new_tokens=p["max_new_tokens"], eos_token_id=eos,
                              pad_token_id=tokenizer.pad_token_id)
    save(args.out/"run.json", dict(protocol_sha256=digest, template_sha256=sha(tokenizer.chat_template.encode()),
         device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
         python=platform.python_version(), transformers=transformers.__version__, eos=sorted(stops)))
    bs = p["batch_size"]
    with torch.inference_mode():
        for arm in (("scoped",) if args.dev else ("view","scoped")):
            with (args.out/(arm+".jsonl")).open("x", encoding="utf-8", newline="\n") as f:
                for i in range(0, len(tasks), bs):
                    batch = tasks[i:i+bs]
                    prompts = [tokenizer.apply_chat_template(
                        [{"role":"system", "content":VIEW if arm=="view" else SYSTEM}, {"role":"user", "content":q}],
                        tokenize=False, add_generation_prompt=True) for uid, q in batch]
                    x = tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
                    y = model.generate(**x, generation_config=config, use_model_defaults=False)
                    sequences = y[:, x.input_ids.shape[1]:].tolist()
                    for (uid, q), prompt, seq in zip(batch, prompts, sequences, strict=True):
                        n = next((k for k, t in enumerate(seq) if t in stops), len(seq))
                        raw = tokenizer.decode(seq[:n], skip_special_tokens=False,
                                               clean_up_tokenization_spaces=False)
                        row = dict(id=uid, question_sha256=sha(q.encode()), prompt_sha256=sha(prompt.encode()),
                                   raw=raw, tokens=n, stop="eos" if n < len(seq) else "length")
                        print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
                    print(arm, i+len(batch), "/", len(tasks), flush=True)


if __name__ == "__main__":
    main()
