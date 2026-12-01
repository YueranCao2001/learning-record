"""Build assistant-only supervision for intent-routing chat examples."""

import json
from dataclasses import dataclass

from judge import VALID_INTENTS


@dataclass(frozen=True)
class TrainingExample:
    input_ids: list[int]
    labels: list[int]
    prompt_tokens: int
    answer_end_index: int

    @property
    def supervised_tokens(self) -> int:
        return self.answer_end_index - self.prompt_tokens + 1


def _render_chat(tokenizer, messages, *, add_generation_prompt: bool) -> list[int]:
    return tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=add_generation_prompt,
    )


def make_training_example(
    tokenizer,
    system_prompt: str,
    query: str,
    expected_intent: str,
    eos_token_id: int,
    sequence_budget: int,
) -> TrainingExample:
    """Supervise the canonical JSON answer and its EOS after the chat prefix."""
    if expected_intent not in VALID_INTENTS:
        raise ValueError(f"Unknown reference intent: {expected_intent!r}")

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]
    answer = json.dumps({"intent": expected_intent}, separators=(",", ":"))
    prompt = _render_chat(tokenizer, messages, add_generation_prompt=True)
    input_ids = _render_chat(
        tokenizer, [*messages, {"role": "assistant", "content": answer}],
        add_generation_prompt=False,
    )
    if len(input_ids) > sequence_budget:
        raise ValueError(f"Training sequence has {len(input_ids)} tokens, budget is {sequence_budget}")

    prompt_tokens = len(prompt)
    if not prompt or input_ids[:prompt_tokens] != prompt:
        raise ValueError("Training sequence does not start with the generation prompt")
    try:
        answer_end_index = input_ids.index(eos_token_id, prompt_tokens)
    except ValueError as exc:
        raise ValueError("Training answer has no EOS token") from exc
    decoded = tokenizer.decode(
        input_ids[prompt_tokens:answer_end_index],
        skip_special_tokens=False, clean_up_tokenization_spaces=False,
    )
    if decoded != answer:
        raise ValueError("Tokenized assistant answer does not match the canonical JSON")

    labels = (
        [-100] * prompt_tokens
        + input_ids[prompt_tokens:answer_end_index + 1]
        + [-100] * (len(input_ids) - answer_end_index - 1)
    )
    return TrainingExample(input_ids, labels, prompt_tokens, answer_end_index)
