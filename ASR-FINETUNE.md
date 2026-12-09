# AeroAssist - Derja speech recognition fine-tuning

Fine-tunes Whisper on Tunisian Derja speech and checks whether it beats the checkpoint the kiosk uses today (`TheBiggyBang/whisper-small-tunisian-derja-ct2`). The output is a CTranslate2 model that `src/asr/whisper_adapter.py` loads without code changes.

## Data

| Corpus | Hugging Face | Train / val / test | What it is | Weight in training |
| --- | --- | --- | --- | ---: |
| `tunisian_asr` | FARUKxAUTO/tunisian-asr-cleaned | 46k / 5.4k / 2.7k | General Derja speech, code-switched with French/English | 0.70 |
| `tunifra` | fbougares/TUNIFRA | 7.8k / 693 / 701 | Radio and podcast speech (transcript + French translation) | 0.15 |
| `slurp_tn` | Elyadata/SLURP-TN | 2.7k / 595 / 893 | Short spoken commands, closest to what people say to a kiosk | 0.15 |

The three are streamed from the Hub and mixed with the weights above (change them with `--weights`). Clips over 30 s (Whisper's window), under 0.3 s or with empty transcripts are dropped.

Any training sentence that also appears in a test split (3+ words, after normalization) is removed, so test scores measure unseen sentences. Turn it off with `--no-dedupe`.

## Method

- Base model `openai/whisper-small`, language token `ar`, task `transcribe` (Whisper has no Tunisian token; the current checkpoint does the same).
- 4000 steps, batch 16, lr 1e-5 with 400 warmup steps, fp16, gradient checkpointing, SpecAugment on.
- Validation every 1000 steps on 150 clips per corpus; the checkpoint with the lowest normalized WER is kept.
- Log-mel features are computed per batch instead of cached (cached features would need ~60 GB).

## Scoring

Derja has no standard spelling, so two WERs are reported:

- **WER** - transcripts compared as written (only diacritics and spacing cleaned).
- **WER (normalized)** - also folds أ/إ/آ to ا, ة to ه, ى to ي, Eastern Arabic digits, French accents, punctuation and casing. This is the fairer number; the raw one shows how much is spelling.

Both models are scored on the same first N test clips per corpus. `--profile app` (default) decodes exactly like the app (faster-whisper, beam 3, VAD on). `--profile notimestamps` decodes the way the model was fine-tuned (no timestamp tokens) and retries at higher temperature when the output loops; use it if the fine-tuned model repeats phrases. CER is included because WER is harsh on clitics like و and ل attached to words.

## Run it on Kaggle

1. Push this branch (`asr-finetune`) to the repo.
2. Upload `notebooks/derja_whisper_finetune_kaggle.ipynb` to Kaggle, set GPU T4 and Internet on, add the `HF_TOKEN` secret.
3. Save & Run All. Download `whisper-small-derja-ct2.zip` from the Output tab.

If a session dies, set `PUSH_TO_HUB = True` with a `HUB_MODEL_ID` from the start; a new session with `RESUME = True` continues from the last pushed checkpoint.

Same steps by hand:

```bash
pip install -r requirements-asr-finetune.txt
export HF_TOKEN=...
python -m src.asr.finetune.train --smoke --output-dir /tmp/smoke
python -m src.asr.finetune.train --output-dir models/whisper-small-derja
python -m src.asr.finetune.export_ct2 models/whisper-small-derja/final models/whisper-small-derja-ct2
python -m src.asr.finetune.evaluate \
    --model current=TheBiggyBang/whisper-small-tunisian-derja-ct2 \
    --model finetuned=models/whisper-small-derja-ct2 \
    --per-corpus 300 --out reports/asr
```

`reports/asr/` gets `report.md` (results table), `results.json` and `samples.csv` (every transcript, worst first, for error analysis).

## Use it in the app

Unzip the model into `models/whisper-small-derja-ct2`, then:

```powershell
$env:AEROASSIST_ASR_MODEL = "models/whisper-small-derja-ct2"
python -m src.asr.cli --file sample.wav
```

Without the variable the app keeps using the current checkpoint.

## Airport vocabulary in the web app

`/api/transcribe` (in `src/passenger_web/api.py`) can add these on top of the model (prompt and post-processing are in `src/asr/airport.py`):

- **Airport prompt (off by default).** An example Derja airport sentence is passed to Whisper as `initial_prompt`. It steers it toward words like الفول, البوابة, الباقاج, تأخر, قداش and toward writing digits and codes (TU 720, B12) directly. In a first test it made transcription worse, so only switch it on to measure it.
- **Post-processing.** Number words become digits and spelled-out letters next to a number become a code: "تي يو سبعة مية و عشرين" → "TU 720", "البوابة بي اثناش" → "البوابة B 12". Known airline codes decide between look-alikes (بي = B or P). Everyday words that sound like letters (اي, في, اش, او) are left alone unless they're clearly part of a code.
- **Decoding without timestamps,** with retries only when the output loops (not on low confidence, which is common for Derja and made retries produce random words), and more CPU threads.

The response has `text` (processed) and `raw_text` (straight from Whisper). Each part can be switched off before launching, to compare:

```bash
export AEROASSIST_ASR_PROMPT=1        # try the airport prompt
export AEROASSIST_ASR_POSTPROCESS=0   # keep numbers as words
export AEROASSIST_ASR_TIMESTAMPS=1    # old decoding
export AEROASSIST_ASR_THREADS=8       # CPU threads (default: half the logical cores)
```

## Limits

- None of the corpora is airport speech. Flight numbers, gate names and airline names will be the weakest part; a few hundred recorded kiosk questions would be the most useful next dataset, and the right test set for the final claim.
- Validation clips are also used to pick the checkpoint, so only test-split numbers should go in the report.
- Corpus licenses weren't visible on the dataset pages; check each card before publishing the model.
