from typing import List, Tuple


IGNORE_INDEX = -100
ASSISTANT_HEADER = "<|im_end|>\n<|im_start|>assistant\n"
ASSISTANT_FOOTER = "<|im_end|>"


def build_generation_suffix(query: str, answer: str) -> str:
    return f"{query}{ASSISTANT_HEADER}{answer}{ASSISTANT_FOOTER}"


def tokenize_suffix_labels(
    tokenizer,
    query: str,
    answer: str,
    max_seq_len: int = 512,
) -> Tuple[str, List[int]]:
    prompt_text = f"{query}{ASSISTANT_HEADER}"
    suffix_text = build_generation_suffix(query, answer)
    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False,
        truncation=False,
    )["input_ids"]
    full_ids = tokenizer(
        suffix_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_seq_len,
    )["input_ids"]
    prompt_len = min(len(prompt_ids), len(full_ids))
    labels = [IGNORE_INDEX] * prompt_len + full_ids[prompt_len:]
    return suffix_text, labels[: len(full_ids)]
