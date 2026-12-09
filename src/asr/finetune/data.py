"""Loading the three Tunisian speech corpora as one training stream.

Everything is streamed from the Hugging Face Hub, so nothing big lands on the
Kaggle disk (20 GB limit). Log-mel features are computed per batch in the
collator rather than cached, because cached Whisper features cost ~1 MB per
clip.
"""

from dataclasses import dataclass

import numpy as np

from src.asr.finetune.normalize import clean_text, normalize_for_wer

SAMPLING_RATE = 16_000
MAX_SECONDS = 30.0      # Whisper's input window
MIN_SECONDS = 0.3
MAX_LABEL_TOKENS = 448  # Whisper decoder limit


@dataclass(frozen=True)
class CorpusSpec:
    name: str
    repo_id: str
    text_column: str
    splits: tuple = (("train", "train"), ("validation", "validation"), ("test", "test"))

    def split(self, role: str) -> str:
        return dict(self.splits)[role]


CORPORA = {
    # ~54k clips of general Derja speech with transcripts
    "tunisian_asr": CorpusSpec("tunisian_asr", "FARUKxAUTO/tunisian-asr-cleaned", "sentence"),
    # ~9.2k radio/podcast clips, transcript + French translation
    "tunifra": CorpusSpec("tunifra", "fbougares/TUNIFRA", "transcription"),
    # ~4.2k spoken commands (SLU), closest in style to kiosk requests
    "slurp_tn": CorpusSpec("slurp_tn", "Elyadata/SLURP-TN", "tun_transcription"),
}

# Sampling weights for the mixed training stream. SLURP-TN is small but its
# short spoken commands look most like what a passenger says to a kiosk, so it
# gets more weight than its size alone would give it.
DEFAULT_WEIGHTS = {"tunisian_asr": 0.70, "tunifra": 0.15, "slurp_tn": 0.15}


def _load(spec: CorpusSpec, role: str, token=None, decode_audio=True):
    from datasets import Audio, load_dataset

    ds = load_dataset(spec.repo_id, split=spec.split(role), streaming=True, token=token)
    cols = ds.column_names
    if cols is not None and not {"audio", spec.text_column} <= set(cols):
        raise ValueError(
            f"{spec.repo_id} [{role}] has columns {cols}; expected 'audio' and "
            f"'{spec.text_column}'. Update CORPORA in src/asr/finetune/data.py."
        )
    ds = ds.select_columns(["audio", spec.text_column])
    if spec.text_column != "text":
        ds = ds.rename_column(spec.text_column, "text")
    return ds.cast_column("audio", Audio(sampling_rate=SAMPLING_RATE, decode=decode_audio))


def protected_texts(names, roles=("test",), token=None, min_words=3) -> set:
    """Normalized transcripts of held-out splits.

    Training rows with the same sentence get dropped, so test scores measure
    unseen sentences rather than memorized ones. Very short utterances
    ("اي", "باهي") are allowed to repeat.
    """
    texts = set()
    for name in names:
        for role in roles:
            for row in _load(CORPORA[name], role, token, decode_audio=False):
                norm = normalize_for_wer(row["text"] or "")
                if len(norm.split()) >= min_words:
                    texts.add(norm)
    return texts


def load_clips(names, role, per_corpus, token=None):
    """First `per_corpus` usable clips of each corpus, decoded into memory.

    Deterministic (stream order), so baseline and fine-tuned models are always
    scored on the same clips.
    """
    clips = []
    for name in names:
        taken = 0
        for row in _load(CORPORA[name], role, token):
            text = clean_text(row["text"] or "")
            array = np.asarray(row["audio"]["array"], dtype=np.float32)
            seconds = len(array) / SAMPLING_RATE
            if not text or not (MIN_SECONDS <= seconds <= MAX_SECONDS):
                continue
            clips.append({"source": name, "text": text, "array": array})
            taken += 1
            if taken >= per_corpus:
                break
    return clips


def train_stream(names, tokenizer, weights=None, exclude=frozenset(), seed=42,
                 shuffle_buffer=500, token=None):
    """Mixed, shuffled, filtered training stream of {array, labels}."""
    from datasets import interleave_datasets

    weights = weights or DEFAULT_WEIGHTS
    probs = np.array([weights[n] for n in names], dtype=float)
    probs = (probs / probs.sum()).tolist()

    streams = [_load(CORPORA[n], "train", token) for n in names]
    ds = streams[0] if len(streams) == 1 else interleave_datasets(
        streams, probabilities=probs, seed=seed, stopping_strategy="all_exhausted"
    )

    def prepare(row):
        text = clean_text(row["text"] or "")
        array = np.asarray(row["audio"]["array"], dtype=np.float32)
        return {
            "array": array,
            "labels": tokenizer(text).input_ids if text else [],
            "seconds": len(array) / SAMPLING_RATE,
            "norm_text": normalize_for_wer(text),
        }

    def keep(row):
        return (
            len(row["labels"]) > 0
            and len(row["labels"]) <= MAX_LABEL_TOKENS
            and MIN_SECONDS <= row["seconds"] <= MAX_SECONDS
            and row["norm_text"] not in exclude
        )

    ds = ds.map(prepare, remove_columns=["audio", "text"])
    ds = ds.filter(keep)
    ds = ds.remove_columns(["seconds", "norm_text"])
    return ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
