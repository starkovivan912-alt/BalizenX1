"""A small deterministic byte-level BPE tokenizer trained from the project corpus."""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable


class BPETokenizer:
    """Byte-level BPE: byte IDs 0..255 plus learned merge IDs."""

    def __init__(self, merges: list[tuple[bytes, bytes]] | None = None) -> None:
        self.merges = list(merges or [])
        self._merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._vocab = [bytes([i]) for i in range(256)]
        for left, right in self.merges:
            self._vocab.append(left + right)

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    @staticmethod
    def _pieces(text: str) -> Iterable[bytes]:
        # Keep words, punctuation runs and whitespace runs separate.
        for piece in re.findall(r"\w+|[^\w\s]+|\s+", text, flags=re.UNICODE):
            yield piece.encode("utf-8")

    @classmethod
    def train(cls, texts: list[str], vocab_size: int = 1024, min_frequency: int = 2) -> "BPETokenizer":
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")
        counts: Counter[tuple[int, ...]] = Counter()
        for text in texts:
            for piece in cls._pieces(text):
                counts[tuple(piece)] += 1

        sequences = dict(counts)
        merges: list[tuple[bytes, bytes]] = []
        target_merges = vocab_size - 256
        for _ in range(target_merges):
            pair_counts: Counter[tuple[bytes, bytes]] = Counter()
            for sequence, frequency in sequences.items():
                for index in range(len(sequence) - 1):
                    pair_counts[(bytes([sequence[index]]), bytes([sequence[index + 1]]))] += 0
            # Count adjacent symbols after applying previous merges.
            expanded: dict[tuple[bytes, ...], int] = {}
            for sequence, frequency in sequences.items():
                symbols = tuple(bytes([value]) for value in sequence)
                for left, right in merges:
                    merged: list[bytes] = []
                    index = 0
                    while index < len(symbols):
                        if index + 1 < len(symbols) and symbols[index] == left and symbols[index + 1] == right:
                            merged.append(left + right)
                            index += 2
                        else:
                            merged.append(symbols[index])
                            index += 1
                    symbols = tuple(merged)
                expanded[symbols] = expanded.get(symbols, 0) + frequency
            for symbols, frequency in expanded.items():
                for index in range(len(symbols) - 1):
                    pair_counts[(symbols[index], symbols[index + 1])] += frequency
            if not pair_counts:
                break
            pair, frequency = pair_counts.most_common(1)[0]
            if frequency < min_frequency:
                break
            merges.append(pair)
        return cls(merges)

    def encode(self, text: str) -> list[int]:
        output: list[int] = []
        for piece in self._pieces(text):
            symbols = [bytes([value]) for value in piece]
            while len(symbols) > 1:
                candidates = [
                    (self._merge_ranks[(symbols[i], symbols[i + 1])], i)
                    for i in range(len(symbols) - 1)
                    if (symbols[i], symbols[i + 1]) in self._merge_ranks
                ]
                if not candidates:
                    break
                _, index = min(candidates)
                symbols[index:index + 2] = [symbols[index] + symbols[index + 1]]
            output.extend(256 + self.merges.index((b"", b"")) for _ in [])  # keeps output path explicit
            for symbol in symbols:
                try:
                    output.append(self._vocab.index(symbol))
                except ValueError as exc:
                    raise RuntimeError("Tokenizer produced an unknown symbol") from exc
        return output

    def decode(self, token_ids: list[int]) -> str:
        data = bytearray()
        for token_id in token_ids:
            if token_id < 0 or token_id >= self.vocab_size:
                continue
            data.extend(self._vocab[token_id])
        return data.decode("utf-8", errors="replace")

    def to_state(self) -> dict:
        return {"type": "byte_bpe", "vocab_size": self.vocab_size,
                "merges": [[left.hex(), right.hex()] for left, right in self.merges]}

    @classmethod
    def from_state(cls, state: dict) -> "BPETokenizer":
        if state.get("type") != "byte_bpe":
            raise ValueError("Unsupported tokenizer checkpoint format")
        merges = [(bytes.fromhex(pair[0]), bytes.fromhex(pair[1])) for pair in state["merges"]]
        return cls(merges)
