"""Extract source-grounded work-order facts with two local adapters and a frozen verifier."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from component_context_router import component_routes
from evaluate_component_verifier import encode_verification, normalized_term, verifier_status
from run_extraction_baseline import MODEL_PROJECT, PROJECT, encode_examples, generate_replies, load_nf4_base, sha256, write_json
from work_order_judge import CONTRACT, SPAN_FIELDS, _unique_object, parse_reply, validate_reply


PILOT_RECEIPT = PROJECT / "results/2026-12-02/component-pilot/train_summary.json"
GENERATION_RECEIPT = PROJECT / "results/2026-12-02/phase1-acceptance/acceptance-summary.json"
FILES = ("adapter_config.json", "adapter_model.safetensors")

SIMPLE_CODE = r"(?=[a-z0-9._/:-]{2,24}\b)(?=[a-z0-9._/:-]*[0-9])[a-z0-9](?:[a-z0-9._/:-]{0,22}[a-z0-9])"
COMBINED_CODE = r"(?:SPN\s*[0-9]{1,6}\s*[,/-]?\s*FMI\s*[0-9]{1,2}|MID\s*[0-9]{1,3}\s+(?:PID|SID|PSID)\s*[0-9]{1,5}(?:\s+FMI\s*[0-9]{1,2})?)"
CODE = rf"\(?\s*(?P<code>{COMBINED_CODE}|{SIMPLE_CODE})(?![\w/-]|:[a-z0-9])"
DISPLAY_CODE = rf"(?P<code>{COMBINED_CODE}|(?=[a-z]+[-._/:]?[0-9])[a-z][a-z0-9._/:-]{{0,22}}[a-z0-9])(?![\w/-]|:[a-z0-9])"
ALARM_PATTERNS = tuple(re.compile(pattern, re.I) for pattern in (
    rf"\b(?:alarm|fault|error|diagnostic|trouble)(?:\s+(?:code|no\.?|number))?\s*(?:[:#=]\s*|\s+){CODE}",
    rf"\b(?:DTC|active\s+code|stored\s+code)(?:\s*[:#=]\s*|\s+){CODE}",
    rf"\b(?:alarm|fault|error|diagnostic)\s+code\s+(?:on|from|shown\s+on)\s+(?:the\s+)?(?:screen|display|panel|dash(?:board)?)(?:\s+[a-z]{{1,24}}){{0,4}}\s*[:#=]\s*{CODE}",
    rf"\bwarning\s+lights?\s*[:#=]\s*{CODE}",
    rf"\b(?:displayed|showed|reported|logged|stored|showing)\s+(?:an?\s+)?(?:code\s*[:#=]?\s*)?{DISPLAY_CODE}",
    rf"(?<![\w/-]){CODE}\s+(?:fault|error|alarm)\s+(?:code\s+)?(?:displayed|active|stored|present|occurred)\b",
))
CLAUSE = re.compile(r"(?:[^.!?;\r\n]|\.(?=\d)|(?<=\bno)\.)+", re.I)
ALARM_BLOCK = re.compile(r"\b(?:no|without|never|check|checking|look\s+up|lookup|reference|manual|example|if|possible|suspected|expected|planned|plan\s+to|scheduled|simulate|test\s+code)\b", re.I)
ALARM_RIGHT_BLOCK = re.compile(r"^\s*(?:psi|kpa|mpa|bar|rpm|volts?|amps?|mm|cm|kg|hz|°[cf]|percent|not\s+(?:present|active|displayed)|(?:for\s+(?:lookup|reference)))\b", re.I)

PAST = re.compile(r"\b(?:replaced|repaired|adjusted|cleaned|serviced|installed|removed|tightened|lubricated|greased|washed|flushed|reset|cleared|refilled|filled|topped\s+up|drained|sealed|welded|reconnected|secured|repacked|reassembled|rebuilt|recalibrated|calibrated|tested|checked|inspected|changed|fitted|performed|carried\s+out)\b", re.I)
ACTION_BLOCK = re.compile(r"\b(?:not|never|without|if|unless|might|could|should|would|will|must|maybe|needs?|require[sd]?|requested|request|recommended|recommend|proposed|scheduled|plan(?:ned)?|pending|awaiting|quoted|suggested|whether|to\s+(?:be|have\s+been))\b", re.I)
ACTION_SWITCH = re.compile(r"\b(?:but|however|although|then)\b", re.I)
ACTION_REQUEST = re.compile(r"\b(?:check|inspect|review|verify|confirm|when)\b", re.I)
ACTION_RIGHT_BLOCK = re.compile(r"^\s*(?:(?:was|is)\s+)?(?:requested|planned|recommended|proposed|pending|scheduled|quoted)\b", re.I)
ACTION_SUBJECT = re.compile(r"^\s*(?:(?:we|I|technician|mechanic|maintenance\s+team|crew)\s+|(?:yesterday|today|previously|already|last\s+shift)\s*[, :]\s*)*(?:(?:has|have|had)\s+)?$", re.I)
ACTION_TAIL = re.compile(r"\s+(?:and\s+(?=(?:was|were|has|have|then|the|\w+ed)\b)|after\s+which\b|because\b|but\b|however\b|then\b)", re.I)


def first_reported_alarm(text):
    """Copy the earliest diagnostic identifier with an affirmative source cue."""
    candidates = []
    for clause in CLAUSE.finditer(text):
        part = clause[0]
        for pattern in ALARM_PATTERNS:
            for match in pattern.finditer(part):
                before = part[:match.start()]
                before = ACTION_SWITCH.split(before)[-1]
                after = part[match.end("code"):]
                if not ALARM_BLOCK.search(before) and not ALARM_RIGHT_BLOCK.match(after):
                    candidates.append((clause.start() + match.start("code"), -len(match["code"]), match["code"]))
    return min(candidates)[2] if candidates else None


def supported_action(value, source):
    """Require a candidate's literal mention and an affirmative past maintenance verb."""
    if not value or value not in source or ACTION_BLOCK.search(value):
        return False
    for occurrence in re.finditer(rf"(?<!\w){re.escape(value)}(?!\w)", source):
        for clause in CLAUSE.finditer(source):
            if not clause.start() <= occurrence.start() < occurrence.end() <= clause.end():
                continue
            part = clause[0]
            for verb in PAST.finditer(value):
                before = part[:occurrence.start() - clause.start() + verb.start()]
                before = ACTION_SWITCH.split(before)[-1]
                after = part[occurrence.end() - clause.start():]
                if ACTION_BLOCK.search(before) or ACTION_REQUEST.search(before) or ACTION_RIGHT_BLOCK.match(after):
                    continue
                if verb[0].casefold() == "changed" and re.search(r"\b(?:pressure|speed|voltage|temperature|reading|level)\s*$", before, re.I):
                    continue
                if verb[0].casefold() == "reset" and not re.search(r"\b(?:was|were|already|has been|have been|yesterday)\b", before, re.I):
                    continue
                return True
    return False


def explicit_action_clause(text):
    """Recover a short, plainly asserted past clause when neither adapter proposed one."""
    for clause in CLAUSE.finditer(text):
        part = clause[0]
        for verb in PAST.finditer(part):
            if not ACTION_SUBJECT.fullmatch(part[:verb.start()]):
                continue
            phrase = ACTION_TAIL.split(part[verb.start():], maxsplit=1)[0].strip(" ,:\t")
            if 2 <= len(phrase.split()) <= 14 and supported_action(phrase, text):
                return phrase
    return None


def parsed_or_none(reply):
    try:
        return parse_reply(reply)
    except ValueError:
        return None


def copied_action(candidate, pilot, asset, source):
    for disposition, parsed in (("trained_adapter", candidate), ("pilot_fallback", pilot)):
        if parsed is not None and parsed["asset"] == asset and supported_action(parsed["historical_action"], source):
            return parsed["historical_action"], disposition
    explicit = explicit_action_clause(source)
    return (explicit, "explicit_past_clause") if explicit else (None, "abstain")


def read_input(path):
    panels = defaultdict(list)
    seen = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line, object_pairs_hook=_unique_object)
        required = {"case_id", "asset", "text"}
        if not isinstance(row, dict) or not required <= row.keys() <= required | {"panel"}:
            raise ValueError(f"Invalid input keys at row {number}")
        case_id, asset, text = (row[key] for key in ("case_id", "asset", "text"))
        panel = row.get("panel", "default")
        if any(not isinstance(value, str) or not value.strip() for value in (case_id, asset, text, panel)) or case_id in seen:
            raise ValueError(f"Invalid or duplicate input at row {number}")
        seen.add(case_id)
        panels[panel].append((case_id, asset, text, None, panel))
    if not panels:
        raise ValueError("At least one work order is required")
    return panels


def canonical(reply):
    return json.dumps(reply, ensure_ascii=False, separators=(",", ":"))


def compose_record(example, pilot, candidate, routed, verified):
    _, asset, source, _, panel = example
    initial = parsed_or_none(pilot["raw_reply"])
    reference = initial.copy() if initial is not None else None
    if verified is not None and reference is not None:
        checked = verifier_status(verified["raw_reply"], reference["component"], source)
        if checked["disposition"] == "clear":
            reference["component"] = None
    else:
        checked = {"disposition": "not_triggered"}
    v2_reply = canonical(reference) if reference is not None else pilot["raw_reply"]
    action, action_source = copied_action(parsed_or_none(candidate["raw_reply"]), initial, asset, source)
    result = {"asset": asset, **dict.fromkeys(SPAN_FIELDS)}
    if reference is not None:
        for field in ("component", "symptom"):
            if reference[field] is not None and reference[field] in source:
                result[field] = reference[field]
    result["alarm_code"] = first_reported_alarm(source)
    result["historical_action"] = action
    raw = canonical(result)
    validate_reply(raw, asset, source)
    return {**pilot, "raw_reply": raw, "panel": panel, "pilot_raw_reply": pilot["raw_reply"],
            "v2_raw_reply": v2_reply, "candidate_raw_reply": candidate["raw_reply"],
            "verifier_raw_reply": verified["raw_reply"] if verified is not None else None,
            "v2_route": routed, "v2_disposition": checked["disposition"], "action_source": action_source,
            "alarm_source": "explicit_report" if result["alarm_code"] is not None else "abstain",
            "candidate_tokens": {key: candidate[key] for key in ("prompt_tokens", "reply_tokens", "stop_reason", "finish_token_id")}}


def adapter_path(path):
    return path / "adapter" if (path / "adapter").is_dir() else path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("input", "cache-dir", "pilot", "candidate", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    input_sha = sha256(args.input)
    panels = read_input(args.input)

    from huggingface_hub import snapshot_download
    from peft import PeftModel
    import torch
    from transformers import AutoTokenizer, GenerationConfig

    protocol_path = MODEL_PROJECT / "protocol.json"
    protocol = json.loads(protocol_path.read_bytes())
    generation = json.loads(GENERATION_RECEIPT.read_bytes())
    decoding = generation["pilot_decoding"]
    config = GenerationConfig(**{key: value for key, value in decoding.items()
                                  if key not in {"batch_size", "padding_side", "use_model_defaults"}})
    if decoding["batch_size"] != 8 or decoding["use_model_defaults"] or config.get_generation_mode().value != "greedy_search":
        parser.error("unexpected frozen decoding settings")
    pilot, candidate = (adapter_path(path) for path in (args.pilot, args.candidate))
    fingerprints = {name: {file: sha256(path / file) for file in FILES}
                    for name, path in (("pilot", pilot), ("candidate", candidate))}
    if fingerprints["pilot"] != json.loads(PILOT_RECEIPT.read_bytes())["adapter_sha256"]:
        parser.error("original pilot adapter does not match its frozen training receipt")
    for directory in (pilot, candidate):
        saved = json.loads((directory / "adapter_config.json").read_bytes())
        if (saved["base_model_name_or_path"], saved["revision"]) != (protocol["model_id"], protocol["model_revision"]):
            parser.error("adapter base model or revision differs from the frozen base")
    snapshot = Path(snapshot_download(protocol["model_id"], revision=protocol["model_revision"],
                                      cache_dir=args.cache_dir, local_files_only=True))
    if any(sha256(snapshot / name) != digest for name, digest in generation["model_metadata_sha256"].items()):
        parser.error("cached model/tokenizer metadata differs from the frozen extraction model")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, padding_side=decoding["padding_side"], local_files_only=True)
    context_path = PROJECT / "component_context_protocol.json"
    verifier_path = PROJECT / "component_verifier_protocol.json"
    context = json.loads(context_path.read_bytes())["context_rules"]
    verifier = json.loads(verifier_path.read_bytes())
    rules = {**verifier["trigger"], "fluid_terms": set(map(normalized_term, verifier["trigger"]["fluid_terms"]))}
    torch.cuda.reset_peak_memory_stats()
    base = load_nf4_base(snapshot, protocol).eval()
    model = PeftModel.from_pretrained(base, pilot, adapter_name="pilot", local_files_only=True, is_trainable=False)
    model.load_adapter(candidate, adapter_name="action", local_files_only=True, is_trainable=False)
    model.eval().requires_grad_(False)

    def generate(inputs):
        if any(len(row[2]) + decoding["max_new_tokens"] > 512 for row in inputs):
            raise ValueError("Work order plus output budget exceeds 512 tokens")
        outputs = {item["sample_id"]: item for item in generate_replies(model, tokenizer, inputs, config, decoding)}
        if list(outputs) != [item[0] for item in inputs]:
            raise RuntimeError("Model reply identities or order changed")
        return outputs

    rows = []
    with torch.inference_mode():
        for examples in panels.values():
            inputs = list(encode_examples(tokenizer, examples, CONTRACT["system_prompt"]))
            model.set_adapter("pilot")
            model.requires_grad_(False)
            pilot_outputs = generate(inputs)
            routed = {}
            for example in examples:
                case_id, _, text, _, _ = example
                initial = parsed_or_none(pilot_outputs[case_id]["raw_reply"])
                if initial is None:
                    continue
                token = initial["component"]
                _, route = component_routes(token, text, rules, context)
                if route is not None:
                    routed[case_id] = (route, encode_verification(tokenizer, verifier["verifier_system_prompt"], example, token))
            with model.disable_adapter():
                verifier_outputs = generate([item[1] for item in routed.values()])
            model.set_adapter("action")
            model.requires_grad_(False)
            action_outputs = generate(inputs)
            for example in examples:
                case_id = example[0]
                rows.append(compose_record(example, pilot_outputs[case_id], action_outputs[case_id],
                                           routed.get(case_id, (None, None))[0], verifier_outputs.get(case_id)))
    if sha256(args.input) != input_sha:
        raise RuntimeError("Inputs changed during inference")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="work-order-runtime-", dir=args.output.parent) as scratch:
        stage = Path(scratch) / "complete"
        stage.mkdir()
        predictions = stage / "predictions.jsonl"
        predictions.write_text("".join(canonical(row) + "\n" for row in rows), encoding="utf-8", newline="\n")
        write_json(stage / "run-receipt.json", {
            "model_id": protocol["model_id"], "model_revision": protocol["model_revision"],
            "adapter_sha256": fingerprints, "runner_sha256": sha256(Path(__file__)),
            "base_protocol_sha256": sha256(protocol_path), "input_sha256": input_sha,
            "predictions_sha256": sha256(predictions), "gpu": torch.cuda.get_device_name(0),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "decoding": decoding, "sequence_budget": 512,
            "panel_counts": {name: len(panel) for name, panel in panels.items()},
            "action_sources": dict(Counter(row["action_source"] for row in rows)),
            "alarm_sources": dict(Counter(row["alarm_source"] for row in rows)),
            "v2_dispositions": dict(Counter(row["v2_disposition"] for row in rows)),
            "v2_protocol_sha256": {path.name: sha256(path) for path in (context_path, verifier_path)},
        })
        stage.rename(args.output)


if __name__ == "__main__":
    main()
