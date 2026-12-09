import numpy as np

from src.v2.asr import SAMPLE_RATE, build_windows, correct_transcript


def test_correction_airline_code_and_digits():
    text, rules = correct_transcript("وقتاش امبركمون متاع تي يو ٧١٢")
    assert text == "وقتاش embarquement متاع TU712"
    assert {r["rule"] for r in rules} == {"digits", "airline_code", "flight_number", "latin_term"}


def test_correction_keeps_ordinary_words():
    # "de 12", "to 12" are not flight numbers; text without rules is untouched
    for value in ["nji de 12 minutes", "go to 12", "بربي ابعث mail لصحبتي"]:
        text, rules = correct_transcript(value)
        assert text == value
        assert rules == []


def test_correction_lowercase_code_needs_three_digits():
    assert correct_transcript("الفول tu 7 1 2")[0] == "الفول TU712"
    assert correct_transcript("tu 12")[0] == "tu 12"


def test_correction_leaves_terms_written_both_ways():
    # فول / باجاج exist in both scripts in the training corpus: untouched
    assert correct_transcript("الفول والباجاج")[0] == "الفول والباجاج"


def test_windows_respect_whisper_limit():
    audio = np.zeros(SAMPLE_RATE * 70, dtype=np.float32)
    windows = build_windows(audio, None)
    assert len(windows) == 3
    assert all(len(w) <= 28 * SAMPLE_RATE for w in windows)
    spans = [(0, SAMPLE_RATE * 20), (SAMPLE_RATE * 25, SAMPLE_RATE * 40)]
    assert [len(w) for w in build_windows(audio, spans)] == [SAMPLE_RATE * 20, SAMPLE_RATE * 15]
