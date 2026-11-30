"""Turn passages into model inputs.

Every passage gets the same instruction prefix, is truncated to `max_len - 1` tokens, gets an EOS token
appended, and is LEFT-padded. Left padding puts each sequence's EOS at position -1, which is where
last-token pooling reads the representation.
"""

from __future__ import annotations

from typing import Callable, Sequence


def format_input(text: str, instruction: str) -> str:
    return f"{instruction}{text}"


def make_encoder(tokenizer) -> Callable[[list[str]], list[list[int]]]:
    """Wrap a HF tokenizer as `texts -> token id lists` without special tokens (we add EOS ourselves)."""

    def encode(texts: list[str]) -> list[list[int]]:
        return tokenizer(list(texts), add_special_tokens=False)["input_ids"]

    return encode


def encode_batch(
    texts: Sequence[str],
    encode: Callable[[list[str]], list[list[int]]],
    *,
    instruction: str,
    max_len: int,
    eos_token_id: int,
    pad_token_id: int,
):
    """Return (input_ids, attention_mask) as LongTensors of shape (batch, longest), left-padded."""
    import torch

    ids = encode([format_input(t, instruction) for t in texts])
    ids = [seq[: max_len - 1] + [eos_token_id] for seq in ids]
    width = max(len(s) for s in ids)
    input_ids = torch.full((len(ids), width), pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(ids), width), dtype=torch.long)
    for i, seq in enumerate(ids):
        input_ids[i, width - len(seq):] = torch.tensor(seq, dtype=torch.long)
        mask[i, width - len(seq):] = 1
    return input_ids, mask
