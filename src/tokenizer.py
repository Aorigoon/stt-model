"""Character-level multilingual tokenizer.

Choice (documented): CHARACTER-LEVEL, not BPE/subword.
Why:
- The output scripts are wildly different (Latin, Arabic/Urdu, Devanagari,
  Chinese). A single BPE trained over all five would fragment the scripts
  unevenly and needs a BPE trainer dependency we do not install.
- Mandarin ASR is standardly character-level: each Han character is one
  token. With a frequency cap (top ~4000 chars) we cover >99% of running
  Chinese text plus all of Latin/Arabic/Devanagari.
- No out-of-vocabulary problem for the covered scripts: any unseen char
  maps to <unk> instead of breaking the pipeline.
- The cost is longer target sequences (roughly one token per character),
  which the transducer handles fine at 40 ms frames.

Vocab file format (JSON):
    {"blank": 0, "unk": 1, "pad": 2,
     "tokens": ["<blank>", "<unk>", "<pad>", "a", "b", ...]}
The index of a token in "tokens" is its id. Special ids are fixed:
blank=0 (RNN-T blank, also used as the predictor SOS), unk=1, pad=2.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

BLANK = "<blank>"
UNK = "<unk>"
PAD = "<pad>"

BLANK_ID = 0
UNK_ID = 1
PAD_ID = 2

_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Light normalization shared by every language.

    Lowercases (a no-op for Arabic/Urdu/Devanagari/Chinese), collapses all
    whitespace runs to a single space, strips leading/trailing space.
    Punctuation and digits are kept as-is.
    """
    return _WS_RE.sub(" ", text.strip().lower())


class CharTokenizer:
    def __init__(self, tokens: list[str]):
        if tokens[BLANK_ID] != BLANK or tokens[UNK_ID] != UNK or tokens[PAD_ID] != PAD:
            raise ValueError("tokens[0:3] must be [<blank>, <unk>, <pad>]")
        self.tokens = list(tokens)
        self.token_to_id = {t: i for i, t in enumerate(self.tokens)}

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    @property
    def blank_id(self) -> int:
        return BLANK_ID

    @property
    def unk_id(self) -> int:
        return UNK_ID

    @property
    def pad_id(self) -> int:
        return PAD_ID

    def encode(self, text: str) -> list[int]:
        """Normalize text and map each character to an id (unk if unseen)."""
        return [self.token_to_id.get(ch, UNK_ID) for ch in normalize_text(text)]

    def decode(self, ids: list[int]) -> str:
        """Join token ids back to text, dropping blank/pad/unk tokens."""
        chars = []
        for i in ids:
            if i in (BLANK_ID, PAD_ID, UNK_ID):
                continue
            chars.append(self.tokens[i])
        return "".join(chars)

    def save(self, path: str | Path) -> None:
        data = {"blank": BLANK_ID, "unk": UNK_ID, "pad": PAD_ID, "tokens": self.tokens}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls(data["tokens"])


def build_vocab(
    transcripts: list[str],
    max_vocab: int = 4096,
    min_count: int = 1,
) -> CharTokenizer:
    """Build a vocab from training transcripts.

    Characters are ranked by frequency; the most frequent
    ``max_vocab - 3`` (room for the special tokens) are kept. The space
    character is always included even if it never appears (e.g. a
    Chinese-only corpus), so word boundaries stay representable.
    """
    counts: Counter[str] = Counter()
    for text in transcripts:
        counts.update(normalize_text(text))
    # Space is always in the vocab.
    counts.setdefault(" ", 0)
    ranked = [ch for ch, c in counts.most_common() if c >= min_count or ch == " "]
    # Deterministic tie-break: most_common is insertion-ordered for ties;
    # re-sort by (-count, char) so the vocab is stable across runs.
    ranked.sort(key=lambda ch: (-counts[ch], ch))
    keep = ranked[: max_vocab - 3]
    return CharTokenizer([BLANK, UNK, PAD] + keep)


def to_wer_text(text: str, lang: str) -> str:
    """Render text for jiwer WER.

    For Mandarin there are no word spaces, so jiwer WER would treat a whole
    sentence as one word. Inserting a space between every character makes
    jiwer's WER equal to character error rate (CER) for zh, which is the
    standard Mandarin metric. Other languages are used as-is.
    """
    if lang == "zh":
        return " ".join(normalize_text(text).replace(" ", ""))
    return normalize_text(text)
