"""Configurable preprocessing used by the NLU experiments.

Modes are deliberately explicit so the report can compare raw text, Arabic
normalisation, light stemming and Arabizi mapping without changing the splits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.v2.text import arabizi_to_arabic, is_protected, normalize_for_model, tokenize_with_offsets

_WHITESPACE = re.compile(r"\s+")

_PREFIXES = (
    "وال",
    "بال",
    "كال",
    "فال",
    "لل",
    "ال",
    "و",
    "ب",
    "ل",
    "ف",
)

_SUFFIXES = (
    "كم",
    "هم",
    "ها",
    "نا",
    "ات",
    "ين",
    "ون",
    "ية",
    "يه",
    "ك",
    "ي",
)


def light_stem_token(token: str) -> str:
    """Very light Arabic/Darija stemmer.

    It only removes a small set of prefixes/suffixes and never touches numbers,
    flight numbers or short tokens.  This is intentionally weaker than ISRI,
    which over-stems dialectal text and destroys negations.
    """

    if len(token) <= 4 or is_protected(token) or any(char.isdigit() for char in token):
        return token
    value = token
    for prefix in _PREFIXES:
        if value.startswith(prefix) and len(value) - len(prefix) >= 3:
            value = value[len(prefix) :]
            break
    for suffix in _SUFFIXES:
        if value.endswith(suffix) and len(value) - len(suffix) >= 3:
            value = value[: -len(suffix)]
            break
    return value


def light_stem(text: str) -> str:
    return " ".join(
        light_stem_token(token["text"]) for token in tokenize_with_offsets(text)
    )


@dataclass(frozen=True)
class Preprocessor:
    """Text -> model input with an explicit configuration."""

    mode: str = "norm"

    MODES = ("raw", "norm", "norm_stem", "norm_arabizi", "arabizi_stem")

    def __post_init__(self) -> None:
        if self.mode not in self.MODES:
            raise ValueError(f"Unknown preprocessing mode: {self.mode}")

    def __call__(self, text: str) -> str:
        if self.mode == "raw":
            return _WHITESPACE.sub(" ", text).strip()
        if self.mode == "norm":
            return normalize_for_model(text)
        if self.mode == "norm_stem":
            return light_stem(normalize_for_model(text))
        if self.mode == "norm_arabizi":
            return normalize_for_model(text, arabizi=True)
        if self.mode == "arabizi_stem":
            return light_stem(normalize_for_model(text, arabizi=True))
        raise AssertionError(self.mode)


def preprocess_many(texts: list[str], mode: str) -> list[str]:
    processor = Preprocessor(mode)
    return [processor(text) for text in texts]
