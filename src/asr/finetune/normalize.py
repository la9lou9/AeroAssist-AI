"""Text cleaning for Derja transcripts.

Two levels:

- clean_text: light cleanup used for training targets. Keeps spelling as
  written (hamza forms, ة, punctuation) so the model still learns to write
  normally.
- normalize_for_wer: aggressive normalization used only for scoring. Derja
  has no fixed spelling, so we fold the variations that don't change the word
  (أ/إ/آ -> ا, ة -> ه, ى -> ي, diacritics, punctuation, casing) before
  counting errors. Raw WER is reported next to it so nothing is hidden.
"""

import re
import unicodedata

_TASHKEEL = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
_INVISIBLE = re.compile(r"[ـ​-‏‪-‮⁦-⁩﻿]")
_SPACES = re.compile(r"\s+")

_EASTERN_DIGITS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)


def clean_text(text: str) -> str:
    """Light cleanup for training labels."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text)
    text = _TASHKEEL.sub("", text)
    return _SPACES.sub(" ", text).strip()


def normalize_for_wer(text: str) -> str:
    """Fold spelling variants so WER counts real word errors only."""
    text = clean_text(text).lower()
    text = text.translate(_EASTERN_DIGITS)
    # NFKD splits أ إ آ ؤ ئ into base letter + hamza/madda mark, and é into
    # e + accent. Dropping the marks folds all of them in one go.
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("ٱ", "ا").replace("ى", "ي").replace("ة", "ه")
    # punctuation and symbols become spaces (aujourd'hui -> aujourd hui on
    # both sides, so it still matches)
    text = "".join(
        " " if unicodedata.category(ch)[0] in "PS" else ch for ch in text
    )
    return _SPACES.sub(" ", text).strip()
