"""Arabic/Arabizi text normalisation with offset-safe helpers.

The functions here deliberately separate two use cases:

* classification models need an aggressive normalisation (lowercase, diacritics
  removed, Arabizi digits mapped, ...), for which offsets do not matter;
* NER needs a normalisation that preserves character positions, or an explicit
  alignment map so entity spans can be moved to the normalised text.

Numbers, flight numbers and negations are protected: they carry the operational
meaning of an airport request and must not disappear during cleaning.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable

# Arabic letters and marks.
_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = "\u0640"

# Same-length Arabic variants.  Tunisian Darija is usually written without
# hamza; unifying these forms reduces sparsity without changing the length.
_LETTER_MAP = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ئ": "ي",
        "ؤ": "و",
        "ة": "ه",
    }
)

# Arabizi digits -> Arabic letters.  Applied only inside alphabetic tokens.
_ARABIZI = str.maketrans(
    {
        "3": "ع",
        "7": "ح",
        "9": "ق",
        "5": "خ",
        "2": "ء",
        "8": "غ",
    }
)

# Tokens with a flight number, a date, a price or a weight must stay untouched.
_PROTECTED_TOKEN = re.compile(
    r"^(?:[A-Za-z]{1,3}\d{2,5}|\d{2,4}[/:.\-]\d{1,2}(?:[/:.\-]\d{1,4})?|\d+(?:[.,]\d+)?)$"
)
_WORD = re.compile(r"[\w\u064B-\u065F\u0670]+(?:['’\-][\w\u064B-\u065F\u0670]+)*|[^\w\s]")
_WHITESPACE = re.compile(r"\s+")

NEGATIONS = {
    "ma",
    "mouch",
    "mou",
    "la",
    "le",
    "walou",
    "ch",
    "مش",
    "ما",
    "لا",
    "مو",
    "والو",
    "بلا",
}


def strip_diacritics(text: str) -> str:
    """Remove Arabic vowel marks and tatweel."""

    return _DIACRITICS.sub("", text).replace(_TATWEEL, "")


def is_protected(token: str) -> bool:
    """Return True when a token must not be transliterated or stemmed."""

    return bool(_PROTECTED_TOKEN.match(token.strip(".,!?؟،؛:")))


def arabizi_to_arabic(text: str) -> str:
    """Map Arabizi digits to Arabic letters, preserving numbers.

    This is intentionally conservative: a token containing several digits or a
    digit attached to a flight-number-like prefix is left unchanged.
    """

    def convert(match: re.Match[str]) -> str:
        token = match.group(0)
        if is_protected(token):
            return token
        if sum(ch.isdigit() for ch in token) > 1:
            return token
        return token.translate(_ARABIZI)

    return _WORD.sub(convert, text)


def normalize_for_model(
    text: str,
    *,
    arabizi: bool = False,
    unify_letters: bool = True,
    lowercase: bool = True,
) -> str:
    """Aggressive normalisation for classifiers.

    It is *not* offset preserving.  Use :func:`normalize_with_alignment` for
    token/span tasks.
    """

    value = unicodedata.normalize("NFKC", text)
    value = strip_diacritics(value)
    if unify_letters:
        value = value.translate(_LETTER_MAP)
    if lowercase:
        # Keep flight numbers / booking references in their original case.
        value = _WORD.sub(
            lambda match: match.group(0)
            if is_protected(match.group(0))
            else match.group(0).casefold(),
            value,
        )
    if arabizi:
        value = arabizi_to_arabic(value)
    value = _WHITESPACE.sub(" ", value).strip()
    return value


@dataclass(frozen=True)
class NormalizedText:
    """Normalised text plus a map to the original character positions."""

    text: str
    # index_map[i] is the original index of normalised character i.
    index_map: tuple[int, ...]

    def span(self, start: int, end: int) -> tuple[int, int]:
        """Map a span in this text back to the original text."""

        if start >= len(self.index_map):
            return len(self.index_map), len(self.index_map)
        original_start = self.index_map[start]
        if end <= start:
            original_end = original_start
        elif end - 1 < len(self.index_map):
            original_end = self.index_map[end - 1] + 1
        else:
            original_end = self.index_map[-1] + 1
        return original_start, original_end


def normalize_with_alignment(
    text: str,
    *,
    unify_letters: bool = True,
    collapse_whitespace: bool = True,
    lowercase: bool = False,
) -> NormalizedText:
    """Offset-preserving normalisation.

    Only same-length replacements are used, except for whitespace collapsing.
    The returned ``index_map`` lets callers translate entity spans back to the
    original text after cleaning.
    """

    chars: list[str] = []
    index_map: list[int] = []
    previous_space = False

    for index, char in enumerate(text):
        if _DIACRITICS.match(char) or char == _TATWEEL:
            continue
        if char.isspace():
            if collapse_whitespace and previous_space:
                continue
            chars.append(" ")
            index_map.append(index)
            previous_space = True
            continue
        previous_space = False
        if unify_letters:
            char = char.translate(_LETTER_MAP)
        if lowercase:
            char = char.casefold()
        chars.append(char)
        index_map.append(index)

    # Do not keep a leading/trailing artificial space.
    while chars and chars[0] == " ":
        chars.pop(0)
        index_map.pop(0)
    while chars and chars[-1] == " ":
        chars.pop()
        index_map.pop()

    return NormalizedText("".join(chars), tuple(index_map))


def tokenize_with_offsets(text: str) -> list[dict[str, object]]:
    """Unicode-aware tokenisation that keeps exact character offsets.

    Words (including flight numbers and Arabic letters), internal apostrophes
    and hyphens are kept together; punctuation is emitted as its own token.
    """

    tokens: list[dict[str, object]] = []
    for match in _WORD.finditer(text):
        tokens.append(
            {
                "text": match.group(0),
                "start": match.start(),
                "end": match.end(),
            }
        )
    return tokens


def bio_from_entities(
    text: str, entities: Iterable[dict[str, object]]
) -> tuple[list[dict[str, object]], list[str], list[dict[str, object]]]:
    """Align character spans to tokens and return BIO tags.

    Returns ``(tokens, tags, aligned_entities)``.  A small number of entities
    start inside a token (for example ``جربة`` inside ``لجربة``); those spans
    are expanded to token boundaries and flagged with ``expanded=True`` so the
    annotation remains trainable and auditable.
    """

    tokens = tokenize_with_offsets(text)
    tags = ["O"] * len(tokens)
    aligned: list[dict[str, object]] = []

    if not tokens:
        return tokens, tags, aligned

    token_starts = [int(token["start"]) for token in tokens]
    token_ends = [int(token["end"]) for token in tokens]

    for entity in sorted(entities, key=lambda item: (item["start"], item["end"])):
        start = int(entity["start"])
        end = int(entity["end"])
        if start < 0 or end > len(text) or start >= end:
            raise ValueError(f"Invalid entity span: {entity!r}")

        first = None
        last = None
        for index, (token_start, token_end) in enumerate(zip(token_starts, token_ends)):
            if token_end <= start:
                continue
            if token_start >= end:
                break
            if first is None:
                first = index
            last = index

        if first is None or last is None:
            raise ValueError(f"Entity does not overlap a token: {entity!r}")

        expanded = token_starts[first] < start or token_ends[last] > end
        label = str(entity["label"]).upper()
        tags[first] = f"B-{label}"
        for index in range(first + 1, last + 1):
            if tags[index] == "O":
                tags[index] = f"I-{label}"

        aligned.append(
            {
                "text": text[token_starts[first] : token_ends[last]],
                "label": label,
                "start_char": start,
                "end_char": end,
                "start_token": first,
                "end_token": last + 1,
                "expanded": expanded,
            }
        )

    return tokens, tags, aligned


def delexicalize(text: str, entities: Iterable[dict[str, object]] = ()) -> str:
    """Replace entities, digits and punctuation for leakage/skeleton checks."""

    value = text
    for entity in sorted(entities, key=lambda item: item["start"], reverse=True):
        start = int(entity["start"])
        end = int(entity["end"])
        value = value[:start] + f"<{entity['label']}>" + value[end:]
    value = re.sub(r"\d+(?:[.,:]\d+)*", "<NUM>", value)
    value = re.sub(r"[^\w\s<>]", " ", value)
    return _WHITESPACE.sub(" ", value).strip().casefold()
