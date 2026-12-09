"""Airport post-processing of Derja transcripts."""

import pytest

from src.asr.airport import postprocess


@pytest.mark.parametrize("spoken, expected", [
    # flight numbers
    ("نحب نسأل على الفول سبعة مية و عشرين تأخر قداش", "نحب نسأل على الفول 720 تأخر قداش"),
    ("تي يو سبعة مية و عشرين", "TU 720"),
    ("الفول بي جي ثلاثة مية و خمسة و ستين", "الفول BJ 365"),   # بي جي -> BJ, not PG
    ("اف ار ثلاث الاف و ميتين", "FR 3200"),
    ("سبع مية و تسعة و تسعين", "799"),
    ("ألفين و خمسة و عشرين", "2025"),
    ("مية و عشرة", "110"),
    # gates, terminals, weights
    ("البوابة بي اثناش", "البوابة B 12"),
    ("البوابة بي", "البوابة B"),
    ("تيرمينال واحد", "تيرمينال 1"),
    ("الباقاج فيه ثلاثة و عشرين كيلو", "الباقاج فيه 23 كيلو"),
])
def test_converts_numbers_and_codes(spoken, expected):
    assert postprocess(spoken) == expected


@pytest.mark.parametrize("sentence", [
    "واحد قالي الطيارة فاتت",   # "someone told me"
    "عندي زوز باقاجات",          # a lone small number reads better as a word
    "الثمن متاع البيليت",         # ثمن = price, not 8
    "اي نحب نمشي",               # اي = yes
    "اش بيك",                    # اش = what
    "او واحد اخر",               # او = or
    "زوز ثلاثة",                 # two separate numbers, ambiguous
    "",
])
def test_leaves_ordinary_words_alone(sentence):
    assert postprocess(sentence) == sentence
