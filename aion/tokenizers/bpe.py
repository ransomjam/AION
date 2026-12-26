"""Byte-Level BPE tokenizer — trained from first principles.

Algorithm (Sennrich et al., 2016 — byte-level variant as in GPT-2):

1. Pre-tokenize the corpus **losslessly**: split raw text into whitespace runs,
   alphanumeric runs, and individual punctuation/symbol characters, preserving
   every character (case and whitespace included).  A byte-level BPE must not
   normalise or case-fold — those steps are lossy and belong to the separate
   word-level ``aion.tokenization`` tools, not here.
2. Encode every pre-token as a sequence of UTF-8 byte symbols
   (``\\x00``..``\\xff``).  The base vocabulary is exactly 256 byte symbols
   plus the four special tokens — no OOV is possible for any Unicode input.
3. Count ``word_freq: {word_tuple: count}`` across the corpus.
4. Iterate:
   a. Count adjacent-pair frequencies, weighted by word count.
   b. Select the most frequent pair; ties broken lexicographically
      (determinism guarantee — same input + params ⇒ same merges.json).
   c. Merge the pair everywhere in the corpus representation.
   d. Append the new symbol to the vocabulary; record a ``MergeStep``.
   e. Repeat until ``vocab_size`` is reached or no pairs remain.
5. Encode: apply merges in learned order (greedy, longest-match via the
   merge rank index).
6. Decode: map ids → byte symbols → concatenate → decode UTF-8
   (``errors='replace'`` so corrupt sequences never raise).

Correctness and readability over speed.  Pair counts are recomputed each
iteration.  An incremental index is a documented future optimization.
"""

from __future__ import annotations

import heapq
import json
import re
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

from .base import MergeStep, Tokenizer, TrainingResult

__all__ = ["ByteLevelBPETokenizer", "CHAT_SPECIAL_TOKENS"]

# ── Special tokens (fixed ids 0-3) ────────────────────────────────────────────
_SPECIALS = ("<pad>", "<unk>", "<bos>", "<eos>")
_PAD, _UNK, _BOS, _EOS = _SPECIALS

# Canonical AION chat, reasoning, and tool-use special tokens.
CHAT_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|eot|>",
    "<|think|>",
    "<|/think|>",
    "<|tool|>",
    "<|/tool|>",
    "<|tool_result|>",
    "<|/tool_result|>",
)

# ── Lossless pre-tokenizer ────────────────────────────────────────────────────
# BPE only ever merges symbols WITHIN a pre-token, never across pre-token
# boundaries.  What the pre-tokenizer separates, the tokenizer can never join.
#
# That makes the leading space decisive.  An earlier version of this pattern put
# whitespace in its own class (``\s+|\w+|[^\s\w]``), which meant a space could
# never merge into the word after it.  Every word then cost two tokens, the bare
# space became 37.8% of the training corpus, and compression sat at 2.3
# characters per token instead of the ~4 a byte-level BPE should reach.  A model
# trained on that spends a third of its capacity and a third of its context
# predicting spaces, and its per-token loss looks far better than the model is,
# because a space after a word is almost free to predict.
#
# So the leading space attaches to its word, following GPT-2 (Radford et al.,
# 2019).  The classes are:
#   " ?\w+"        an optional single leading space, then alphanumerics
#   " ?[^\s\w]+"   an optional single leading space, then punctuation/symbols
#   "\s+(?!\S)"    a whitespace run not followed by a token (trailing runs)
#   "\s+"          any remaining whitespace (multiple spaces, newlines)
#
# Losslessness is unchanged: every character falls in exactly one pre-token and
# concatenating them reproduces the input byte for byte, which
# ``test_bpe.py`` asserts directly.
_PRETOKEN_RE = re.compile(r" ?\w+| ?[^\s\w]+|\s+(?!\S)|\s+", re.UNICODE)


def _pretokenize(text: str) -> list[str]:
    """Split ``text`` into lossless pre-tokens (whitespace and case preserved)."""
    return _PRETOKEN_RE.findall(text)

# ── Byte symbol encoding ──────────────────────────────────────────────────────
# Each of the 256 possible byte values is represented as a printable symbol so
# that the vocabulary and merge rules are human-readable in JSON.
# We use the Latin-1 Supplement + a private-use mapping for control bytes,
# matching the GPT-2 convention (Radford et al., 2019).

def _build_byte_encoder() -> dict[int, str]:
    """Map each byte value 0-255 to a unique printable Unicode character."""
    # Bytes that are already printable ASCII or Latin-1 keep their character.
    printable = (
        list(range(ord("!"), ord("~") + 1))   # 33-126
        + list(range(ord("¡"), ord("¬") + 1)) # 161-172
        + list(range(ord("®"), ord("ÿ") + 1)) # 174-255
    )
    enc: dict[int, str] = {b: chr(b) for b in printable}
    # Remaining bytes (control chars, space, etc.) map to U+0100 onwards.
    extra = 0
    for b in range(256):
        if b not in enc:
            enc[b] = chr(256 + extra)
            extra += 1
    return enc


_BYTE_ENC: dict[int, str] = _build_byte_encoder()
_BYTE_DEC: dict[str, int] = {v: k for k, v in _BYTE_ENC.items()}


def _word_to_bytes(word: str) -> tuple[str, ...]:
    """Encode a pre-token string as a tuple of byte symbols."""
    return tuple(_BYTE_ENC[b] for b in word.encode("utf-8"))


def _symbols_to_str(symbols: tuple[str, ...]) -> str:
    """Decode a symbol tuple back to a UTF-8 string."""
    raw = bytes(_BYTE_DEC[s] for s in symbols if s in _BYTE_DEC)
    return raw.decode("utf-8", errors="replace")


# ── Core BPE helpers ──────────────────────────────────────────────────────────

def _count_pairs(word_freq: dict[tuple, int]) -> Counter:
    """Count adjacent-pair frequencies weighted by word count."""
    counts: Counter = Counter()
    for symbols, freq in word_freq.items():
        for a, b in zip(symbols, symbols[1:]):
            counts[(a, b)] += freq
    return counts


def _best_pair(counts: Counter) -> tuple[str, str] | None:
    """Return the most frequent pair; ties broken lexicographically."""
    if not counts:
        return None
    return max(counts, key=lambda p: (counts[p], (-ord(p[0][0]), -ord(p[1][0])) if p[0] and p[1] else (0, 0)))


def _merge_pair(
    word_freq: dict[tuple, int],
    pair: tuple[str, str],
    new_token: str,
) -> dict[tuple, int]:
    """Apply one merge rule to the entire corpus representation."""
    a, b = pair
    new_word_freq: dict[tuple, int] = {}
    for symbols, freq in word_freq.items():
        merged: list[str] = []
        i = 0
        while i < len(symbols):
            if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                merged.append(new_token)
                i += 2
            else:
                merged.append(symbols[i])
                i += 1
        new_word_freq[tuple(merged)] = freq
    return new_word_freq


def _corpus_token_count(word_freq: dict[tuple, int]) -> int:
    return sum(len(syms) * freq for syms, freq in word_freq.items())


# ── Tokenizer ─────────────────────────────────────────────────────────────────

class ByteLevelBPETokenizer(Tokenizer):
    """Byte-Level BPE tokenizer trained from first principles.

    Supports atomic special tokens (including AION chat/reasoning/tool tokens)
    and an incremental pair-frequency heap for fast vocabulary training.
    """

    algorithm = "bpe-byte-v1"

    def __init__(self) -> None:
        self._merges: list[tuple[str, str]] = []          # ordered merge rules
        self._vocab: list[str] = []                        # index = id
        self._token_to_id: dict[str, int] = {}
        self._merge_rank: dict[tuple[str, str], int] = {}  # pair -> rank (for encode)
        self._special_tokens: list[str] = list(_SPECIALS)
        self._special_re: re.Pattern | None = None
        self._encode_cache: dict[str, list[int]] = {}

    def _rebuild_special_regex(self) -> None:
        if not self._special_tokens:
            self._special_re = None
            return
        # Longest-first ensures overlapping tokens match greedily.
        ordered = sorted(set(self._special_tokens), key=len, reverse=True)
        pattern = "(" + "|".join(re.escape(tok) for tok in ordered) + ")"
        self._special_re = re.compile(pattern)

    def add_special_tokens(self, tokens: Iterable[str]) -> list[int]:
        """Register additional atomic special tokens at the end of the vocab."""
        ids: list[int] = []
        changed = False
        for tok in tokens:
            if not isinstance(tok, str) or not tok:
                raise ValueError(f"special token must be a non-empty string, got {tok!r}")
            if tok not in self._token_to_id:
                tid = len(self._vocab)
                self._vocab.append(tok)
                self._token_to_id[tok] = tid
                changed = True
            if tok not in self._special_tokens:
                self._special_tokens.append(tok)
                changed = True
            ids.append(self._token_to_id[tok])
        if changed:
            self._rebuild_special_regex()
            self._encode_cache.clear()
        return ids

    # ── Training ──────────────────────────────────────────────────────────────

    def train(
        self,
        corpus: Iterable[str],
        *,
        vocab_size: int,
        progress_fn=None,
        dataset_fingerprint: str = "",
        extra_specials: Iterable[str] | None = None,
        **kwargs,
    ) -> TrainingResult:
        """Train BPE on ``corpus`` until ``vocab_size`` is reached.

        Uses an incremental inverted index + max-heap over adjacent pairs so
        each merge only updates words containing the chosen pair.
        """
        specials: list[str] = list(_SPECIALS)
        if extra_specials:
            for tok in extra_specials:
                if tok not in specials:
                    specials.append(tok)

        base_vocab_size = len(specials) + 256
        if vocab_size < base_vocab_size:
            raise ValueError(
                f"vocab_size must be >= {base_vocab_size} "
                f"({len(specials)} specials + 256 base bytes); got {vocab_size}"
            )

        t0 = time.monotonic()

        # ── 1. Build word frequency table ─────────────────────────────────────
        # Strip any special tokens from corpus text before counting pre-tokens
        # so merges never learn fragments of chat control tags.
        special_split_re = None
        if extra_specials:
            ordered = sorted(set(specials), key=len, reverse=True)
            special_split_re = re.compile("|".join(re.escape(t) for t in ordered))

        raw_freq: Counter = Counter()
        for doc in corpus:
            chunks = special_split_re.split(doc) if special_split_re else [doc]
            for chunk in chunks:
                if not chunk:
                    continue
                for word in _pretokenize(chunk):
                    raw_freq[word] += 1

        # Fail early on an empty corpus rather than emitting a degenerate
        # tokenizer that has learned no merges.
        if not raw_freq:
            raise ValueError(
                "tokenizer training received no text: the corpus is empty. "
                "Prepare a non-empty dataset before training the tokenizer."
            )

        # Indexed word table for incremental pair updates
        words: list[list[str]] = []
        freqs: list[int] = []
        base_tokens = 0
        for word, freq in raw_freq.items():
            syms = list(_word_to_bytes(word))
            words.append(syms)
            freqs.append(freq)
            base_tokens += len(syms) * freq

        # ── 2. Base vocabulary & initial pair index ───────────────────────────
        vocab: list[str] = list(specials) + [_BYTE_ENC[b] for b in range(256)]
        merges: list[tuple[str, str]] = []

        pair_counts: dict[tuple[str, str], int] = defaultdict(int)
        pair_to_words: dict[tuple[str, str], set[int]] = defaultdict(set)
        for wi, syms in enumerate(words):
            f = freqs[wi]
            for j in range(len(syms) - 1):
                p = (syms[j], syms[j + 1])
                pair_counts[p] += f
                pair_to_words[p].add(wi)

        def _heap_key(p: tuple[str, str], count: int):
            k0 = ord(p[0][0]) if p[0] else 0
            k1 = ord(p[1][0]) if p[1] else 0
            return (-count, k0, k1, p[0], p[1])

        heap: list[tuple] = [_heap_key(p, c) for p, c in pair_counts.items() if c > 0]
        heapq.heapify(heap)

        n_merges_target = vocab_size - len(vocab)
        merge_history: list[MergeStep] = []
        corpus_tokens = base_tokens

        def _progress(done: int, total: int, msg: str = "") -> None:
            if progress_fn:
                progress_fn(done / total if total else 1.0, msg)

        # ── 3. Incremental BPE merge loop ─────────────────────────────────────
        for rank in range(n_merges_target):
            pair = None
            pair_freq = 0
            while heap:
                neg_c, _, _, p0, p1 = heapq.heappop(heap)
                cand = (p0, p1)
                cur = pair_counts.get(cand, 0)
                if cur > 0 and cur == -neg_c:
                    pair = cand
                    pair_freq = cur
                    break
            if pair is None:
                break

            a, b = pair
            new_token = a + b
            affected = pair_to_words.pop(pair, None)
            dirty: set[tuple[str, str]] = set()

            if affected:
                for wi in list(affected):
                    syms = words[wi]
                    n = len(syms)
                    if n < 2:
                        continue
                    # Quick scan to confirm (a, b) still exists in this word
                    has_pair = False
                    for j in range(n - 1):
                        if syms[j] == a and syms[j + 1] == b:
                            has_pair = True
                            break
                    if not has_pair:
                        continue

                    f = freqs[wi]
                    # Remove old adjacent pairs
                    for j in range(n - 1):
                        old_p = (syms[j], syms[j + 1])
                        pair_counts[old_p] -= f
                        dirty.add(old_p)

                    # Apply merge left-to-right
                    merged: list[str] = []
                    i = 0
                    while i < n:
                        if i < n - 1 and syms[i] == a and syms[i + 1] == b:
                            merged.append(new_token)
                            i += 2
                        else:
                            merged.append(syms[i])
                            i += 1
                    corpus_tokens -= (n - len(merged)) * f
                    words[wi] = merged

                    # Add new adjacent pairs
                    for j in range(len(merged) - 1):
                        new_p = (merged[j], merged[j + 1])
                        pair_counts[new_p] += f
                        pair_to_words[new_p].add(wi)
                        dirty.add(new_p)

            pair_counts.pop(pair, None)
            for dp in dirty:
                c = pair_counts.get(dp, 0)
                if c > 0:
                    heapq.heappush(heap, _heap_key(dp, c))
                else:
                    pair_counts.pop(dp, None)
                    pair_to_words.pop(dp, None)

            merges.append(pair)
            vocab.append(new_token)

            merge_history.append(MergeStep(
                rank=rank,
                pair=pair,
                new_token=new_token,
                pair_freq=pair_freq,
                vocab_size=len(vocab),
                corpus_tokens=corpus_tokens,
            ))

            _progress(rank + 1, n_merges_target,
                      f"merge {rank + 1}/{n_merges_target}: {pair[0]!r}+{pair[1]!r}")

        training_time = time.monotonic() - t0

        # ── 4. Commit the trained state ───────────────────────────────────────
        self._merges = merges
        self._vocab = vocab
        self._token_to_id = {tok: i for i, tok in enumerate(vocab)}
        self._merge_rank = {pair: rank for rank, pair in enumerate(merges)}
        self._special_tokens = list(specials)
        self._rebuild_special_regex()
        self._encode_cache.clear()

        # ── 5. Compute metrics ────────────────────────────────────────────────
        final_tokens = corpus_tokens
        compression = round(base_tokens / final_tokens, 4) if final_tokens else 1.0

        total_words = sum(raw_freq.values())
        avg_tokens_per_word = round(final_tokens / total_words, 4) if total_words else 0.0

        metrics = {
            "base_vocab_size": base_vocab_size,
            "final_vocab_size": len(vocab),
            "merge_count": len(merges),
            "compression_ratio": compression,
            "avg_tokens_per_word": avg_tokens_per_word,
            "fertility": avg_tokens_per_word,
            "training_time_s": round(training_time, 3),
            "dataset_fingerprint": dataset_fingerprint,
        }

        return TrainingResult(merge_history=merge_history, metrics=metrics)

    # ── Encoding ──────────────────────────────────────────────────────────────

    def _encode_word(self, word: str, unk_id: int) -> list[int]:
        cached = self._encode_cache.get(word)
        if cached is not None:
            return cached
        symbols = list(_word_to_bytes(word))
        merge_rank = self._merge_rank
        max_rank = len(merge_rank)
        while len(symbols) > 1:
            best_rank = max_rank
            best_i = -1
            for i in range(len(symbols) - 1):
                r = merge_rank.get((symbols[i], symbols[i + 1]), max_rank)
                if r < best_rank:
                    best_rank = r
                    best_i = i
            if best_i == -1:
                break
            new_tok = symbols[best_i] + symbols[best_i + 1]
            symbols = symbols[:best_i] + [new_tok] + symbols[best_i + 2:]
        out = [self._token_to_id.get(s, unk_id) for s in symbols]
        if len(self._encode_cache) < 50_000:
            self._encode_cache[word] = out
        return out

    def encode(self, text: str, *, allow_special: bool = True) -> list[int]:
        """Encode ``text`` to token ids using learned merges and atomic specials."""
        if not text:
            return []
        unk_id = self._token_to_id.get(_UNK, 1)
        ids: list[int] = []

        if allow_special and self._special_re is not None:
            chunks = self._special_re.split(text)
            special_set = set(self._special_tokens)
            for chunk in chunks:
                if not chunk:
                    continue
                if chunk in special_set and chunk in self._token_to_id:
                    ids.append(self._token_to_id[chunk])
                else:
                    for word in _pretokenize(chunk):
                        ids.extend(self._encode_word(word, unk_id))
            return ids

        for word in _pretokenize(text):
            ids.extend(self._encode_word(word, unk_id))
        return ids

    def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
        """Decode token ids back to a string."""
        special_ids = {
            self._token_to_id[s]
            for s in self._special_tokens
            if s in self._token_to_id
        }
        if skip_special_tokens:
            symbols: list[str] = []
            for i in ids:
                if not (0 <= i < len(self._vocab)) or i in special_ids:
                    continue
                for ch in self._vocab[i]:
                    symbols.append(ch)
            return _symbols_to_str(tuple(symbols))

        parts: list[str] = []
        buf: list[str] = []
        for i in ids:
            if not (0 <= i < len(self._vocab)):
                continue
            if i in special_ids:
                if buf:
                    parts.append(_symbols_to_str(tuple(buf)))
                    buf.clear()
                parts.append(self._vocab[i])
            else:
                for ch in self._vocab[i]:
                    buf.append(ch)
        if buf:
            parts.append(_symbols_to_str(tuple(buf)))
        return "".join(parts)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, directory: Path) -> None:
        """Write ``merges.json`` and ``vocabulary.json`` into ``directory``."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        merges_payload = {
            "version": 1,
            "algorithm": self.algorithm,
            "merges": [list(pair) for pair in self._merges],
        }
        (directory / "merges.json").write_text(
            json.dumps(merges_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        vocab_payload = {
            "version": 1,
            "algorithm": self.algorithm,
            "tokens": self._vocab,
            "special_tokens": self._special_tokens,
        }
        (directory / "vocabulary.json").write_text(
            json.dumps(vocab_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "ByteLevelBPETokenizer":
        """Load a trained tokenizer from ``directory``."""
        directory = Path(directory)
        merges_data = json.loads((directory / "merges.json").read_text(encoding="utf-8"))
        vocab_data = json.loads((directory / "vocabulary.json").read_text(encoding="utf-8"))

        tok = cls()
        tok._merges = [tuple(pair) for pair in merges_data["merges"]]
        tok._vocab = vocab_data["tokens"]
        tok._token_to_id = {t: i for i, t in enumerate(tok._vocab)}
        tok._merge_rank = {tuple(pair): rank for rank, pair in enumerate(tok._merges)}
        tok._special_tokens = list(vocab_data.get("special_tokens", _SPECIALS))
        tok._rebuild_special_regex()
        return tok

    # ── Introspection ─────────────────────────────────────────────────────────

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    @property
    def special_tokens(self) -> tuple[str, ...]:
        return tuple(self._special_tokens)

    def token_to_id(self, token: str) -> int | None:
        return self._token_to_id.get(token)

    def id_to_token(self, token_id: int) -> str | None:
        if 0 <= token_id < len(self._vocab):
            return self._vocab[token_id]
        return None

    # ── special token ids ─────────────────────────────────────────────────────
    # The four core specials occupy fixed ids 0-3 (see ``_SPECIALS``).  Resolve
    # them through ``_token_to_id`` so the ids stay correct even if the layout
    # ever changes, with the fixed positions as the fallback before training.

    @property
    def pad_id(self) -> int:
        return self._token_to_id.get(_PAD, 0)

    @property
    def unk_id(self) -> int:
        return self._token_to_id.get(_UNK, 1)

    @property
    def bos_id(self) -> int:
        return self._token_to_id.get(_BOS, 2)

    @property
    def eos_id(self) -> int:
        return self._token_to_id.get(_EOS, 3)

    @property
    def eot_id(self) -> int:
        return self._token_to_id.get("<|eot|>", self.eos_id)
