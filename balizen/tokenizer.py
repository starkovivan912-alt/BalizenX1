"""A deterministic byte-level tokenizer with no external vocabulary."""

from __future__ import annotations


class ByteTokenizer:
    """Maps each UTF-8 byte to an integer in [0, 255]."""

    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        data = bytes(int(token_id) for token_id in token_ids)
        return data.decode("utf-8", errors="replace")
