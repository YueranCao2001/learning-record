"""Check the prefix probe against complete original-prompt greedy generations."""
import argparse
from copy import deepcopy
import gc
import math
from pathlib import Path

from prefix_triad_v23 import (MANIFEST, NATIVE, PREFIX, archive, check, encode, inputs, load,
                              read_cases, sha, summarize)

FROZEN = "e44639cfb177275a9360f35997774fa876bcc1082622d023d0ae7c45f151ca01"


def prepare(root):
    path = root/"scores/prefix.json"
    check(sha(path)==FROZEN,"changed first-token measurements")
    report = load(path)
    meta, tasks = inputs(root)
    check(meta==report["meta"] and report["summary"]==summarize(report,tasks),"changed probe")
    return report


def decode(root,snapshot,report):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from run_baseline import MODEL_REVISION, WEIGHTS_SHA256, MAX_NEW_TOKENS, read_cases as images
    from measure_gap_digits import query

    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"CUDA BF16 required")
    check(snapshot.name==MODEL_REVISION and sha(snapshot/"model.safetensors")==WEIGHTS_SHA256,
          "unexpected base")
    adapter = root/"train/triad/adapter"
    check(all(sha(adapter/k)==v for k,v in report["meta"]["adapter"].items()), "unexpected adapter")
    source = {q["case_id"]:(q,image) for q,image in images(root/"transfer/data"/MANIFEST)}
    proc = AutoProcessor.from_pretrained(snapshot,local_files_only=True)
    ids = lambda s:proc.tokenizer.encode(s,add_special_tokens=False)
    digits = report["digit_ids"]
    check([[d] for d in digits]==[ids(str(i)) for i in range(10)],"token map drift")
    runs = {}
    empty = dict(prefix="",gold_digit="0",wrong_digit="1")
    for arm,style in NATIVE.items():
        model = Qwen3VLForConditionalGeneration.from_pretrained(snapshot,local_files_only=True,
            dtype=torch.bfloat16,attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
        if arm=="triad":
            model = PeftModel.from_pretrained(model,adapter,local_files_only=True).eval()
        config = deepcopy(model.generation_config)
        config.do_sample = False
        config.temperature = config.top_p = config.top_k = None
        config.max_new_tokens = MAX_NEW_TOKENS
        check(config.use_cache is True,"expected cached decode")
        runs[arm] = {}
        with torch.inference_mode():
            for row in report["tasks"]:
                k = row["case_id"]
                q,image = source[k]
                batch,_ = query(proc,empty,q["question"],image,row["input_tokens"])
                gen = model.generate(**batch.to("cuda:0"), generation_config=config,
                    use_model_defaults=False,return_dict_in_generate=True,output_logits=True)
                tokens = gen.sequences[0,row["input_tokens"]:].tolist()
                prefix = ids(PREFIX[style])
                check(tokens[:len(prefix)]==prefix,"native prefix changed")
                logits = gen.logits[len(prefix)][0].float()
                top = int(logits.argmax().item())
                check(top==tokens[len(prefix)] and top in digits,"non-greedy numeric choice")
                output = proc.tokenizer.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                runs[arm][k] = dict(output=output,generated_tokens=len(tokens),
                                    first=digits.index(top),digits=logits[digits].tolist())
                del gen
        print(arm,len(runs[arm]),"full generations",flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return runs


def validate(task,item,pred):
    values,digit = item["digits"],item["first"]
    check(type(digit) is int and 0<=digit<10 and len(values)==10 and all(map(math.isfinite,values))
          and values[digit]==max(values), "non-maximal first digit")
    check(item["output"].startswith(PREFIX[NATIVE[task]]+str(digit)), "digit disagrees with text")
    return all(item[k]==pred[k] for k in ("output","generated_tokens"))


def audit(root,report,runs):
    check(runs.keys()==NATIVE.keys(),"missing model")
    result = {}
    for arm in NATIVE:
        original = read_cases(root/"transfer"/arm/"predictions.jsonl")
        check(set(runs[arm])=={q["case_id"] for q in report["tasks"]},"wrong coverage")
        changed,drift,correct = [],[],0
        for q in report["tasks"]:
            k = q["case_id"]
            record = runs[arm][k]
            if not validate(arm,record,original[k]):
                changed.append(k)
            top = report["summary"]["all"]["tops"][k][arm][NATIVE[arm]]
            if record["first"]!=top:
                drift.append(k)
            correct += record["first"]==int(str(q["expected"])[0])
        result[arm] = dict(n=len(runs[arm]),changed_vs_original=changed,
                           changed_vs_forward=drift,correct_first_digit=correct)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--root",type=Path,required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--model-snapshot",type=Path)
    action.add_argument("--replay",action="store_true")
    args = parser.parse_args()
    report = prepare(args.root)
    folder = args.root/"scores"
    runs = (load(folder/"decode.json")["runs"] if args.replay else
            decode(args.root,args.model_snapshot.resolve(),report))
    stats = audit(args.root,report,runs)
    data = dict(scope="Native greedy decoding diagnostic only. No gate or score change.",
                prefix=FROZEN,script=sha(Path(__file__)),runs=runs,stats=stats)
    archive(folder,{"decode.json":encode(data)},args.replay)
    print(stats)
