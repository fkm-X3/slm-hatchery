"""Byte-level tokenizer.

256 byte tokens plus one BOS token. There is no vocabulary to maintain, no
merges to train, and every Markdown file in the world is already in-vocabulary.
It is not efficient. It is thin, and it is yours to replace.
"""

from __future__ import annotations

from collections.abc import Iterable

BOS = 256
VOCAB_SIZE = 257


def encode(text: str, *, add_bos: bool = True) -> list[int]:
    """Turn text into token ids. UTF-8 bytes, optionally led by BOS."""
    ids = list(text.encode("utf-8"))
    return [BOS, *ids] if add_bos else ids


def decode(ids: Iterable[int]) -> str:
    """Turn token ids back into text. Special tokens are dropped."""
    data = bytes(int(i) for i in ids if 0 <= int(i) < 256)
    return data.decode("utf-8", errors="replace")
