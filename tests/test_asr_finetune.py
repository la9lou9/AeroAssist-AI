"""Tests for the Derja Whisper fine-tuning helpers (no network, no model download)."""

import pytest

from src.asr.finetune.normalize import clean_text, normalize_for_wer


def test_clean_text_keeps_spelling_but_drops_diacritics_and_tatweel():
    assert clean_text("  الطيّارة   فاتــت ") == "الطيارة فاتت"
    assert clean_text("") == ""
    assert clean_text(None) == ""


def test_normalize_folds_spelling_variants():
    assert normalize_for_wer("أنا إمشي للطيارة") == normalize_for_wer("انا امشي للطياره")
    assert normalize_for_wer("على") == normalize_for_wer("علي")
    assert normalize_for_wer("الفول ٧٢٠") == "الفول 720"


def test_normalize_handles_french_code_switching():
    assert normalize_for_wer("Aujourd'hui, le Vol!") == "aujourd hui le vol"
    assert normalize_for_wer("bagage enregistré") == "bagage enregistre"


def test_normalize_strips_arabic_punctuation():
    assert normalize_for_wer("وين الباب؟ ، شكرا.") == "وين الباب شكرا"


def test_word_error_rates_ignore_empty_references():
    pytest.importorskip("jiwer")
    pytest.importorskip("torch")
    from src.asr.finetune.train import word_error_rates

    m = word_error_rates(["وين الباب", ""], ["وين الباب", "شي"])
    assert m["wer"] == 0.0 and m["wer_norm"] == 0.0
    m = word_error_rates(["الطيارة فاتت"], ["الطياره فاتت"])
    assert m["wer"] == 0.5 and m["wer_norm"] == 0.0


def test_collator_masks_padding_and_drops_start_token():
    pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    from src.asr.finetune.train import SpeechCollator

    class FakeFE:
        def __call__(self, arrays, sampling_rate, return_tensors):
            import torch

            class Out:
                input_features = torch.zeros(len(arrays), 80, 3000)
            return Out()

    class FakeTok:
        def pad(self, batch, return_tensors):
            import torch
            ids = batch["input_ids"]
            n = max(map(len, ids))
            return {
                "input_ids": torch.tensor([x + [0] * (n - len(x)) for x in ids]),
                "attention_mask": torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in ids]),
            }

    class FakeProc:
        feature_extractor = FakeFE()
        tokenizer = FakeTok()

    batch = [{"array": np.zeros(16000, dtype="float32"), "labels": [99, 5, 6, 7]},
             {"array": np.zeros(8000, dtype="float32"), "labels": [99, 5]}]
    out = SpeechCollator(FakeProc(), decoder_start_token_id=99)(batch)
    assert out["input_features"].shape == (2, 80, 3000)
    assert out["labels"].tolist() == [[5, 6, 7], [5, -100, -100]]


def test_parse_weights():
    pytest.importorskip("torch")
    from src.asr.finetune.train import parse_weights

    assert parse_weights("tunisian_asr=0.7, slurp_tn=0.3") == {"tunisian_asr": 0.7, "slurp_tn": 0.3}
    assert parse_weights(None) is None
