"""A byte-level BPE tokenizer, trained only on your own corpus.

Byte-pair encoding starts from the 256 possible byte values, so any UTF-8
text can be represented. Training repeatedly finds the most frequent
adjacent pair of tokens and merges it into a new token. Frequent words and
word pieces become single tokens, so each model step covers more text than
one character at a time.

Text is first split into chunks (words, numbers, punctuation, whitespace)
and merges never cross a chunk boundary, as in GPT-2.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
import heapq
import re
from typing import Any

# Letters (any script), digits in runs of up to three, other symbols, and
# whitespace. A single leading space stays attached to the following word.
PATTERN = (
    r"'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+|_+|\s+(?!\S)|\s+"
)
END_OF_TEXT = "<|endoftext|>"


def _merge(tokens: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    merged, position = [], 0
    while position < len(tokens):
        if position + 1 < len(tokens) and tokens[position] == pair[0] and tokens[position + 1] == pair[1]:
            merged.append(new_id)
            position += 2
        else:
            merged.append(tokens[position])
            position += 1
    return merged


class BPETokenizer:
    """Byte-level BPE with one special token that separates documents."""

    def __init__(self, merges: Iterable[Iterable[int]], pattern: str = PATTERN,
                 special_tokens: Iterable[str] = ()) -> None:
        self.merges: list[tuple[int, int]] = []
        self.pattern = pattern
        self._regex = re.compile(pattern)
        self._ranks: dict[tuple[int, int], int] = {}
        self._token_bytes: list[bytes] = [bytes([value]) for value in range(256)]
        for merge in merges:
            pair = tuple(merge)
            if (
                len(pair) != 2
                or not all(isinstance(t, int) and not isinstance(t, bool) for t in pair)
                or not all(0 <= t < len(self._token_bytes) for t in pair)
            ):
                raise ValueError(f"Invalid BPE merge: {merge!r}.")
            if pair in self._ranks:
                raise ValueError(f"Duplicate BPE merge: {merge!r}.")
            self._ranks[pair] = len(self.merges)
            self.merges.append(pair)
            self._token_bytes.append(self._token_bytes[pair[0]] + self._token_bytes[pair[1]])
        self.end_of_text_id = len(self._token_bytes)
        # Extra markers such as chat roles get IDs after end-of-text. Like
        # end-of-text, ordinary text never encodes to them.
        self.special_tokens = list(special_tokens)
        if len(set(self.special_tokens)) != len(self.special_tokens) or END_OF_TEXT in self.special_tokens:
            raise ValueError("Special tokens must be unique and must not repeat the end-of-text marker.")
        if not all(isinstance(token, str) and token for token in self.special_tokens):
            raise ValueError("Special tokens must be nonempty text.")
        self._special_ids = {token: self.end_of_text_id + 1 + i for i, token in enumerate(self.special_tokens)}
        self._special_text = {i: token for token, i in self._special_ids.items()}
        self._special_text[self.end_of_text_id] = END_OF_TEXT
        self._cache: dict[str, tuple[int, ...]] = {}

    @property
    def vocab_size(self) -> int:
        # bytes + merged tokens + end-of-text + other special tokens
        return len(self._token_bytes) + 1 + len(self.special_tokens)

    def special_id(self, token: str) -> int:
        if token == END_OF_TEXT:
            return self.end_of_text_id
        if token not in self._special_ids:
            raise KeyError(f"Tokenizer has no special token {token!r}.")
        return self._special_ids[token]

    def with_special_tokens(self, tokens: Iterable[str]) -> "BPETokenizer":
        """A copy with extra special tokens appended; existing IDs keep their meaning."""
        added = [token for token in tokens if token not in self._special_ids]
        return BPETokenizer(self.merges, self.pattern, self.special_tokens + added)

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int, pattern: str = PATTERN,
              verbose: bool = False) -> "BPETokenizer":
        """Learn merges from texts until the vocabulary reaches vocab_size."""
        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size < 257:
            raise ValueError("vocab_size must be at least 257 (256 bytes + end-of-text).")
        regex = re.compile(pattern)
        chunk_counts: Counter[str] = Counter()
        for text in texts:
            chunk_counts.update(regex.findall(text))
        words = [list(chunk.encode("utf-8")) for chunk in chunk_counts]
        freqs = list(chunk_counts.values())

        # Count every adjacent pair once, then update counts only for the
        # chunks a merge touches, instead of recounting the whole corpus.
        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_words: dict[tuple[int, int], set[int]] = defaultdict(set)
        for index, (word, freq) in enumerate(zip(words, freqs)):
            for pair in zip(word, word[1:]):
                pair_counts[pair] += freq
                pair_words[pair].add(index)
        # Max-heap by count; ties go to the smallest pair so training is deterministic.
        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(heap)

        merges: list[tuple[int, int]] = []
        target_merges = vocab_size - 257
        while len(merges) < target_merges and heap:
            negative_count, pair = heapq.heappop(heap)
            if pair_counts.get(pair, 0) != -negative_count:
                continue  # stale entry: this pair's count changed after it was pushed
            new_id = 256 + len(merges)
            merges.append(pair)
            changed: set[tuple[int, int]] = set()
            for index in sorted(pair_words.pop(pair, ())):
                word, freq = words[index], freqs[index]
                merged = _merge(word, pair, new_id)
                if len(merged) == len(word):
                    continue
                for old in zip(word, word[1:]):
                    pair_counts[old] -= freq
                    changed.add(old)
                for new in zip(merged, merged[1:]):
                    pair_counts[new] += freq
                    pair_words[new].add(index)
                    changed.add(new)
                words[index] = merged
            changed.discard(pair)
            pair_counts.pop(pair, None)
            for other in changed:
                count = pair_counts.get(other, 0)
                if count > 0:
                    heapq.heappush(heap, (-count, other))
                else:
                    pair_counts.pop(other, None)
            if verbose and len(merges) % 1000 == 0:
                print(f"  {len(merges):,}/{target_merges:,} merges", flush=True)
        return cls(merges, pattern)

    def _encode_chunk(self, chunk: str) -> tuple[int, ...]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        tokens = list(chunk.encode("utf-8"))
        never = len(self.merges)
        while len(tokens) > 1:
            # Apply the earliest-learned merge present, matching training order.
            rank = min(self._ranks.get(pair, never) for pair in zip(tokens, tokens[1:]))
            if rank == never:
                break
            tokens = _merge(tokens, self.merges[rank], 256 + rank)
        result = tuple(tokens)
        if len(self._cache) < 2_000_000:
            self._cache[chunk] = result
        return result

    def encode(self, text: str) -> list[int]:
        """Encode ordinary text. The end-of-text marker is never produced from text."""
        ids: list[int] = []
        for chunk in self._regex.findall(text):
            ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        pieces = []
        for token_id in ids:
            if not isinstance(token_id, int) or isinstance(token_id, bool) or not 0 <= token_id < self.vocab_size:
                raise ValueError(f"Invalid BPE token ID: {token_id!r}.")
            if token_id in self._special_text:
                pieces.append(self._special_text[token_id].encode("utf-8"))
            else:
                pieces.append(self._token_bytes[token_id])
        # Generation can stop mid-character; show a replacement mark, not an error.
        return b"".join(pieces).decode("utf-8", errors="replace")

    def to_dict(self) -> dict[str, Any]:
        data = {"type": "bpe", "merges": [list(pair) for pair in self.merges], "pattern": self.pattern}
        if self.special_tokens:
            data["special_tokens"] = list(self.special_tokens)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BPETokenizer":
        if not isinstance(data, Mapping) or data.get("type") != "bpe" or not isinstance(data.get("merges"), list):
            raise ValueError("A saved BPE tokenizer must have type 'bpe' and a 'merges' list.")
        pattern = data.get("pattern", PATTERN)
        if not isinstance(pattern, str):
            raise ValueError("A saved BPE tokenizer's pattern must be text.")
        special_tokens = data.get("special_tokens", [])
        if not isinstance(special_tokens, list):
            raise ValueError("A saved BPE tokenizer's special_tokens must be a list.")
        return cls(data["merges"], pattern, special_tokens)
