"""A deterministic byte-level BPE tokenizer trained from the project corpus."""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable


class BPETokenizer:
    """Byte-level BPE with UTF-8 byte fallback IDs 0..255."""

    def __init__(self, merges: list[tuple[bytes, bytes]] | None = None) -> None:
        self.merges = list(merges or [])
        self._merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._vocab = [bytes([i]) for i in range(256)]
        for left, right in self.merges:
            self._vocab.append(left + right)
        self._ids = {token: index for index, token in enumerate(self._vocab)}

    @property
    def vocab_size(self) -> int:
        return len(self._vocab) + 1

    @property
    def eos_token_id(self) -> int:
        return len(self._vocab)

    @staticmethod
    def _pieces(text: str) -> Iterable[bytes]:
        for piece in re.findall(r"\w+|[^\w\s]+|\s+", text, flags=re.UNICODE):
            yield piece.encode("utf-8")

    @classmethod
    def train(cls, texts: list[str], vocab_size: int = 1024, min_frequency: int = 2) -> "BPETokenizer":
        if vocab_size < 257:
            raise ValueError("vocab_size must be at least 257, including EOS")
        sequences: Counter[tuple[bytes, ...]] = Counter()
        for text in texts:
            for piece in cls._pieces(text):
                sequences[tuple(bytes([value]) for value in piece)] += 1

        merges: list[tuple[bytes, bytes]] = []
        for _ in range(vocab_size - 257):
            pair_counts: Counter[tuple[bytes, bytes]] = Counter()
            for symbols, frequency in sequences.items():
                for index in range(len(symbols) - 1):
                    pair_counts[(symbols[index], symbols[index + 1])] += frequency
            if not pair_counts:
                break
            pair, frequency = pair_counts.most_common(1)[0]
            if frequency < min_frequency:
                break

            updated: Counter[tuple[bytes, ...]] = Counter()
            left, right = pair
            for symbols, count in sequences.items():
                merged: list[bytes] = []
                index = 0
                while index < len(symbols):
                    if index + 1 < len(symbols) and symbols[index] == left and symbols[index + 1] == right:
                        merged.append(left + right)
                        index += 2
                    else:
                        merged.append(symbols[index])
                        index += 1
                updated[tuple(merged)] += count
            sequences = updated
            merges.append(pair)
        return cls(merges)

    def encode(self, text: str) -> list[int]:
        output: list[int] = []
        for piece in self._pieces(text):
            symbols = [bytes([value]) for value in piece]
            while len(symbols) > 1:
                best_rank = None
                best_index = -1
                for index in range(len(symbols) - 1):
                    rank = self._merge_ranks.get((symbols[index], symbols[index + 1]))
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank, best_index = rank, index
                if best_index < 0:
                    break
                symbols[best_index:best_index + 2] = [
                    symbols[best_index] + symbols[best_index + 1]
                ]
            output.extend(self._ids[symbol] for symbol in symbols)
        return output

    def decode(self, token_ids: list[int]) -> str:
        data = bytearray()
        for token_id in token_ids:
            if 0 <= token_id < len(self._vocab):
                data.extend(self._vocab[token_id])
        return data.decode("utf-8", errors="replace")

    def to_state(self) -> dict:
        return {
            "type": "byte_bpe",
            "vocab_size": self.vocab_size,
            "eos_token_id": self.eos_token_id,
            "merges": [[left.hex(), right.hex()] for left, right in self.merges],
        }

    @classmethod
    def from_state(cls, state: dict) -> "BPETokenizer":
        if state.get("type") != "byte_bpe":
            raise ValueError("Unsupported tokenizer checkpoint format")
        merges = [(bytes.fromhex(pair[0]), bytes.fromhex(pair[1])) for pair in state["merges"]]
        return cls(merges)
