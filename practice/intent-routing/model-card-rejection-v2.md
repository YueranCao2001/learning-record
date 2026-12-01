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

# Qwen3-4B CLINC intent routing QLoRA v2

The step-85 adapter passed all four predefined project gates on the frozen 2026-12-01 confirmation cohort. It classifies one English utterance into one of 11 scoped intents or `out_of_scope` and emits a JSON object with a single `intent` field. The results cover offline benchmark inputs. Live financial workflows, multilingual inputs and multi-intent requests are outside the evaluated scope. [Label and decoding contract](https://github.com/YueranCao2001/learning-record/blob/23db6e3f30536061813b9ae6b4365549c1f9b6f7/practice/intent-routing/protocol.json)

## Training and checkpoint selection

The training run added 160 hard negatives from the CLINC150 training split to the original 650 examples. These negatives span eight out-of-scope intents and use the `out_of_scope` label. The run used 4-bit NF4 with double quantization, BF16 compute, LoRA rank 8 and alpha 16, learning rate `1e-4`, gradient accumulation 8 and a 384-token sequence budget. The selected checkpoint had consumed 680 examples and 5,029 supervised tokens. Steps 60, 85 and 102 were compared on the original development split, where only step 85 passed all four gates. The checkpoint was frozen before confirmation inference. [Selection record](https://github.com/YueranCao2001/learning-record/blob/main/practice/intent-routing/results/2026-12-01/rejection-v2/selection.json)

## Confirmation results

The main cohort contained 330 previously unused in-scope rows from the original CLINC150 training split and 200 previously unused rows from `oos_test`. The same-domain diagnostic used 40 previously unused rows from the original test split. Sample IDs and normalized text were disjoint from project training, development and the earlier fixed test. The two conditions used the same pinned base revision, prompt, batch size of eight, greedy decoding, 32-token generation budget and strict JSON judge. [Confirmation manifest](https://github.com/YueranCao2001/learning-record/blob/main/practice/intent-routing/results/2026-12-01/rejection-v2/confirmation_manifest.json) · [Paired summary](https://github.com/YueranCao2001/learning-record/blob/main/practice/intent-routing/results/2026-12-01/rejection-v2/confirmation/confirmation-summary.json)

| Gate | Base | v2 | Requirement |
| --- | ---: | ---: | --- |
| Strict JSON validity | 528/530 (99.62%) | 530/530 (100.00%) | At least 98% |
| In-scope macro F1 | 95.60% | 98.34% | Gain of at least 2 percentage points |
| Official OOS recall | 198/200 (99.00%) | 196/200 (98.00%) | Loss of at most 2 percentage points |
| In-scope false rejection | 6/330 (1.82%) | 1/330 (0.30%) | Increase of at most 2 percentage points |

Same-domain rejection improved from 27/40 to 32/40 and is tracked separately from the four gates. The v2 adapter falsely accepted four official OOS examples on this cohort, compared with two for the base.

## Artifacts and attribution

Load the PEFT adapter over `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`. The base model carries Apache-2.0 terms. [Pinned base checkpoint](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)

| Artifact | SHA-256 |
| --- | --- |
| `adapter_model.safetensors` | `05b2bf6227114c33ddecf91eb3f511f3f4fa230f40be49e76b357315ed559d84` |
| `adapter_config.json` | `dab4a89339210baecc1517d5c03b081368919aa914797f991cbd23894a1e7e29` |
| Confirmation manifest | `fddee507f18be06873b8eb5adcee727fdfc3c626d84766d0b31729041d711020` |
| 570 paired predictions | `95800c35caea6602169679fb3cbe311042097e69a7077dd112aeb5c3d060ce71` |

The data comes from Larson et al.'s CLINC150 benchmark at source revision `828f8093932c8fe6ca7936c3d2e52903b1c523de`, distributed under CC BY 3.0. The confirmation manifest records the source file hash and label mapping. Evaluation evidence is in the public GitHub repository. The model files are in a private Hugging Face repository. [Larson et al., 2019](https://aclanthology.org/D19-1131/) · [Upstream data license](https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/LICENSE)
