"""Lightweight deterministic Arabic subword tokenizer for offline tests & tiny dry-runs.

Mimics the Hugging Face Fast Tokenizer interface (`word_ids()`, `sequence_ids()`,
`offset_mapping`, `return_overflowing_tokens`) so unit tests and `--tiny_dummy_model`
dry-runs can verify subword alignment, sliding-window chunking, and full training loops
without downloading external checkpoints.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


class _SimpleEncoding(dict):
    """Dict-like encoding object exposing `.word_ids()` and `.sequence_ids()`."""

    def __init__(self, data: Dict[str, Any]) -> None:
        super().__init__(data)
        self._word_ids = data.get("_word_ids")
        self._sequence_ids = data.get("_sequence_ids")

    def word_ids(self, batch_index: int = 0) -> List[Optional[int]]:
        if self._word_ids is None:
            return []
        if self._word_ids and isinstance(self._word_ids[0], list):
            return self._word_ids[batch_index]
        return self._word_ids

    def sequence_ids(self, batch_index: int = 0) -> List[Optional[int]]:
        if self._sequence_ids is None:
            return []
        if self._sequence_ids and isinstance(self._sequence_ids[0], list):
            return self._sequence_ids[batch_index]
        return self._sequence_ids


class SimpleArabicTokenizer:
    """Deterministic hash-based subword tokenizer supporting Arabic prefix splitting."""

    def __init__(self, vocab_size: int = 2048) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.cls_token_id = 1
        self.sep_token_id = 2
        self.unk_token_id = 3

    def _piece_to_id(self, piece: str) -> int:
        digest = hashlib.md5(piece.encode("utf-8")).digest()
        raw = int.from_bytes(digest[:4], "little")
        return 4 + (raw % (self.vocab_size - 4))

    def _split_arabic_word_to_subwords(self, word: str) -> List[Tuple[str, int, int]]:
        """Split long Arabic words into 2 subwords to realistically test subword alignment."""
        if len(word) >= 5:
            mid = len(word) // 2
            return [(word[:mid], 0, mid), (word[mid:], mid, len(word))]
        return [(word, 0, len(word))]

    def _tokenize_text_with_offsets(self, text: str) -> List[Tuple[int, Tuple[int, int]]]:
        """Whitespace + subword tokenization returning `(token_id, (char_start, char_end))`."""
        result: List[Tuple[int, Tuple[int, int]]] = []
        idx = 0
        n = len(text)
        while idx < n:
            while idx < n and text[idx].isspace():
                idx += 1
            if idx >= n:
                break
            start = idx
            while idx < n and not text[idx].isspace():
                idx += 1
            word = text[start:idx]
            for piece, rel_s, rel_e in self._split_arabic_word_to_subwords(word):
                result.append((self._piece_to_id(piece), (start + rel_s, start + rel_e)))
        return result

    def __call__(
        self,
        text: Union[str, Sequence[str]],
        text_pair: Optional[str] = None,
        is_split_into_words: bool = False,
        truncation: Union[bool, str] = True,
        max_length: int = 512,
        stride: int = 128,
        return_overflowing_tokens: bool = False,
        return_offsets_mapping: bool = False,
        return_attention_mask: bool = True,
    ) -> _SimpleEncoding:
        if is_split_into_words:
            words = list(text)  # type: ignore[arg-type]
            input_ids = [self.cls_token_id]
            word_ids: List[Optional[int]] = [None]
            for w_idx, w in enumerate(words):
                for piece, _, _ in self._split_arabic_word_to_subwords(str(w)):
                    if len(input_ids) >= max_length - 1:
                        break
                    input_ids.append(self._piece_to_id(piece))
                    word_ids.append(w_idx)
                if len(input_ids) >= max_length - 1:
                    break
            input_ids.append(self.sep_token_id)
            word_ids.append(None)

            return _SimpleEncoding(
                {
                    "input_ids": input_ids,
                    "attention_mask": [1] * len(input_ids),
                    "_word_ids": word_ids,
                }
            )

        # Pair mode (Extractive QA with sliding window)
        q_toks = self._tokenize_text_with_offsets(str(text))
        c_toks = self._tokenize_text_with_offsets(str(text_pair or ""))

        max_q = min(len(q_toks), max(8, max_length // 4))
        q_toks = q_toks[:max_q]
        # Reserve [CLS] + q + [SEP] + c + [SEP]
        max_c_per_chunk = max(1, max_length - len(q_toks) - 3)
        step = max(1, max_c_per_chunk - min(stride, max_c_per_chunk - 1))

        chunks_input_ids: List[List[int]] = []
        chunks_attn_mask: List[List[int]] = []
        chunks_offsets: List[List[Tuple[int, int]]] = []
        chunks_seq_ids: List[List[Optional[int]]] = []

        start_c = 0
        while True:
            c_slice = c_toks[start_c : start_c + max_c_per_chunk]
            ids = (
                [self.cls_token_id]
                + [t[0] for t in q_toks]
                + [self.sep_token_id]
                + [t[0] for t in c_slice]
                + [self.sep_token_id]
            )
            offsets = (
                [(0, 0)]
                + [t[1] for t in q_toks]
                + [(0, 0)]
                + [t[1] for t in c_slice]
                + [(0, 0)]
            )
            seq_ids: List[Optional[int]] = (
                [None]
                + [0] * len(q_toks)
                + [None]
                + [1] * len(c_slice)
                + [None]
            )
            chunks_input_ids.append(ids)
            chunks_attn_mask.append([1] * len(ids))
            chunks_offsets.append(offsets)
            chunks_seq_ids.append(seq_ids)

            if not return_overflowing_tokens or (start_c + max_c_per_chunk >= len(c_toks)):
                break
            start_c += step

        return _SimpleEncoding(
            {
                "input_ids": chunks_input_ids,
                "attention_mask": chunks_attn_mask,
                "offset_mapping": chunks_offsets,
                "_sequence_ids": chunks_seq_ids,
            }
        )
