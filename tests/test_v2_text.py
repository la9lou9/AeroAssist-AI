from src.v2.preprocess import Preprocessor, light_stem_token
from src.v2.text import (
    bio_from_entities,
    normalize_for_model,
    normalize_with_alignment,
    tokenize_with_offsets,
)


def test_normalization_keeps_flight_numbers_and_negation():
    text = "ماعنديش فول TU720، مش متأكد"
    value = normalize_for_model(text, arabizi=True)
    assert "TU720" in value
    assert "مش" in value
    assert "ma" not in value


def test_alignment_maps_spans_back():
    text = "الفول متاعي تأخّر"
    normalized = normalize_with_alignment(text)
    assert "تاخر" in normalized.text
    start = normalized.text.index("تاخر")
    original_start, original_end = normalized.span(start, start + 4)
    assert text[original_start:original_end].startswith("تأخ")


def test_bio_alignment_simple():
    text = "الرحلة TU720 للباب B8"
    entities = [
        {"text": "TU720", "label": "FLIGHT_NUMBER", "start": 7, "end": 12},
        {"text": "B8", "label": "GATE", "start": 19, "end": 21},
    ]
    tokens, tags, aligned = bio_from_entities(text, entities)
    assert len(tokens) == len(tags)
    assert "B-FLIGHT_NUMBER" in tags
    assert "B-GATE" in tags
    assert all(not entity["expanded"] for entity in aligned)


def test_bio_alignment_expands_attached_preposition():
    text = "وين نجم نلقي billet لجربة؟"
    entities = [{"text": "جربة", "label": "DESTINATION", "start": 21, "end": 25}]
    tokens, tags, aligned = bio_from_entities(text, entities)
    assert len(tokens) == len(tags)
    assert any(tag.startswith("B-DESTINATION") for tag in tags)
    assert aligned[0]["expanded"] is True


def test_tokenizer_offsets_roundtrip():
    text = "TU720 من تونس إلى باريس 03/02/2027"
    for token in tokenize_with_offsets(text):
        assert text[token["start"] : token["end"]] == token["text"]


def test_preprocessor_modes():
    text = "الفاليزة متاعي 20 kg"
    for mode in Preprocessor.MODES:
        value = Preprocessor(mode)(text)
        assert "20" in value
        assert "kg" in value


def test_light_stem_protects_numbers():
    assert light_stem_token("TU720") == "TU720"
    assert light_stem_token("20") == "20"
