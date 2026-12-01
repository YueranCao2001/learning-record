---
base_model: Qwen/Qwen3-4B-Instruct-2507
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
language:
  - en
tags:
  - qlora
  - intent-routing
  - experimental
---

# Qwen3-4B CLINC intent routing QLoRA

**Experimental adapter evaluated on 2026-12-01.** The candidate passed three of four preset gates on the fixed test. In-scope macro F1 increased by 2.67 percentage points. Official out-of-scope (OOS) recall fell from 198/200 to 191/200, a loss of 3.50 points against a maximum allowed loss of 2 points. The base model serves as the reference for this experiment. [Fixed-test report](https://github.com/YueranCao2001/learning-record/blob/13e2e10e61c10697ee2ac58b556eb47158c63bc0/practice/intent-routing/results/2026-12-01/fixed-test/eval_summary.json)

## Intended use and limits

Use this PEFT adapter for offline experiments with one English utterance at a time. The requested output is a JSON object with exactly one `intent` field, for example `{"intent":"report_lost_card"}`. The vocabulary covers `balance`, `bill_balance`, `bill_due`, `pay_bill`, `transfer`, `transactions`, `report_fraud`, `report_lost_card`, `card_declined`, `credit_limit`, `credit_limit_change` and `out_of_scope`. [Prompt and output contract](https://github.com/YueranCao2001/learning-record/blob/13e2e10e61c10697ee2ac58b556eb47158c63bc0/practice/intent-routing/protocol.json)

Outputs are intent labels for inspection. The evaluation covers English single-intent benchmark inputs. Account operations such as transfers, bill payments, fraud handling and freezes fall outside the evaluated scope, alongside real customer routing, other languages and multi-intent requests. [Evaluation scope](https://github.com/YueranCao2001/learning-record/blob/13e2e10e61c10697ee2ac58b556eb47158c63bc0/practice/intent-routing/README.md#任务与数据)

## Data and training

This project selects a subset of **CLINC150** from the authors' original splits at revision `828f8093932c8fe6ca7936c3d2e52903b1c523de`. It maps original OOS records to `out_of_scope` and treats four bank-adjacent intents outside the project vocabulary as a separate same-domain rejection set. The upstream data is CC BY 3.0. The manifest records the authors, pinned source SHA-256, sample IDs and label mapping. [Larson et al., 2019](https://aclanthology.org/D19-1131/) · [Upstream data license](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/LICENSE) · [Dataset manifest](https://github.com/YueranCao2001/learning-record/blob/13e2e10e61c10697ee2ac58b556eb47158c63bc0/practice/intent-routing/data_manifest.json)

The adapter trained for one epoch on 650 examples with 4,700 supervised tokens and 82 AdamW updates. It used 4-bit NF4 with double quantization and BF16 compute, LoRA rank 8 and alpha 16, microbatch size 1, gradient accumulation 8, learning rate `1e-4` and a 384-token sequence budget. The run used one RTX 5070 with CUDA 12.8, PyTorch 2.7.1+cu128, Transformers 4.57.1, Accelerate 1.10.1, PEFT 0.17.1 and bitsandbytes 0.48.2. [Training summary](https://github.com/YueranCao2001/learning-record/blob/13e2e10e61c10697ee2ac58b556eb47158c63bc0/practice/intent-routing/results/2026-12-01/candidate/train_summary.json)

## Evaluation

The two conditions used the same base revision, prompt, greedy decoding and strict JSON judge. The fixed test contains 330 in-scope utterances across 11 labels and 200 official OOS utterances. Macro F1 averages the 11 in-scope labels equally. The 40 same-domain OOS examples form a separate diagnostic set. [Frozen protocol](https://github.com/YueranCao2001/learning-record/blob/13e2e10e61c10697ee2ac58b556eb47158c63bc0/practice/intent-routing/protocol.json) · [570 paired records](https://github.com/YueranCao2001/learning-record/blob/13e2e10e61c10697ee2ac58b556eb47158c63bc0/practice/intent-routing/results/2026-12-01/fixed-test/fixed-paired.jsonl)

| Metric | Base | Candidate |
| --- | ---: | ---: |
| Fixed-test task accuracy | 504/530 (95.09%) | 510/530 (96.23%) |
| Fixed-test strict JSON validity | 530/530 (100%) | 530/530 (100%) |
| Fixed-test in-scope macro F1 | 94.29% | 96.96% |
| Fixed-test official OOS recall | 198/200 (99.00%) | 191/200 (95.50%) |
| Fixed-test in-scope false rejection | 11/330 (3.33%) | 2/330 (0.61%) |
| Same-domain OOS rejection | 27/40 (67.50%) | 18/40 (45.00%) |

The candidate made seven additional false accepts on official OOS examples. Same-domain rejection fell most for `freeze_account`, from 8/10 to 0/10. The 320-item validation split showed in-scope macro F1 rising from 96.18% to 99.31% and official OOS recall falling from 99/100 to 95/100. [Fixed-test gates and error pairs](https://github.com/YueranCao2001/learning-record/blob/13e2e10e61c10697ee2ac58b556eb47158c63bc0/practice/intent-routing/results/2026-12-01/fixed-test/eval_summary.json) · [Validation comparison](https://github.com/YueranCao2001/learning-record/blob/13e2e10e61c10697ee2ac58b556eb47158c63bc0/practice/intent-routing/results/2026-12-01/candidate/candidate-dev-summary.json)

## Artifacts and reproduction

Load the PEFT adapter over `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`. The base checkpoint carries Apache-2.0 terms. For the comparison, use the locked chat template, left padding, batch size 8, greedy decoding and a 32-token generation budget. [Pinned base checkpoint](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) · [Base license](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/LICENSE) · [Reproduction commands](https://github.com/YueranCao2001/learning-record/blob/13e2e10e61c10697ee2ac58b556eb47158c63bc0/practice/intent-routing/README.md#固定测试复跑入口)

| Adapter file | SHA-256 |
| --- | --- |
| `adapter_model.safetensors` | `8bcf35489f5203d133ef6cf6cf8e4032783401a888e0b5300694b5498d58c601` |
| `adapter_config.json` | `64a114b155977769031302a0cdccdf60c9767d08fafff93640a69f87644e9325` |

The GitHub evidence links refer to a pinned commit and require access to the private learning-record repository. [Evaluation runner](https://github.com/YueranCao2001/learning-record/blob/13e2e10e61c10697ee2ac58b556eb47158c63bc0/practice/intent-routing/evaluate_fixed_test.py)
