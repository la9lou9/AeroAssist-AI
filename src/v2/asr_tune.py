"""Tune and benchmark Whisper decoding on SLURP-TN without touching the final split.

SLURP-TN only ships a test split (893 utterances).  It is shuffled once with a
fixed seed and cut into:

* dev      (300): every decoding choice is selected here;
* held-out (593): evaluated once at the end, for the current app settings and
  the selected settings only.

Selection is greedy, stage by stage, on dev WER (CER breaks ties):
language/no-repeat -> beam size -> Silero VAD -> text prompt.

Outputs ``models/v2/asr/decoding.json`` (used by the API),
``reports/v2/asr_tuning.json`` and ``reports/v2/asr_tuning.md``.

Usage::

    python -m src.v2.asr_tune
    python -m src.v2.asr_tune --dev 100   # quicker
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict, replace
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import torch

from src.v2.asr import DECODING_PATH, DEFAULT_MODEL_ID, DecodingConfig, WhisperASR
from src.v2.asr_eval import PARQUET, load_audio, normalize
from src.v2.data import REPORTS_V2, write_json

SEED = 42
LATIN = re.compile(r"[a-z][a-z'\-]*")

# What /api/transcribe did before this work: language auto-detected, greedy,
# no_repeat_ngram_size=3, no VAD, no prompt.
APP_BEFORE = DecodingConfig(language=None, num_beams=1, no_repeat_ngram_size=3, use_vad=False, prompt=None)


def label(config: DecodingConfig) -> str:
    return (
        f"lang={config.language or 'auto'} beams={config.num_beams} "
        f"norepeat={config.no_repeat_ngram_size} vad={'on' if config.use_vad else 'off'} "
        f"prompt={config.prompt or 'none'}"
    )


def latin_recall(refs: list[str], hyps: list[str]) -> float | None:
    """Share of Latin-script reference words (code-switching) found in the hypothesis."""

    hit = total = 0
    for ref, hyp in zip(refs, hyps):
        words = LATIN.findall(ref)
        if not words:
            continue
        pool = hyp.split()
        for word in words:
            total += 1
            if word in pool:
                hit += 1
                pool.remove(word)
    return hit / total if total else None


def evaluate(asr: WhisperASR, audios: list[np.ndarray], refs: list[str], config: DecodingConfig) -> dict:
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    raw_h, cor_h, lat, changed, no_speech = [], [], [], 0, 0
    for audio in audios:
        result = asr.transcribe(audio, config)
        lat.append(result.inference_seconds)
        raw_h.append(normalize(result.raw_text) or "∅")
        cor_h.append(normalize(result.text) or "∅")
        changed += bool(result.corrections)
        no_speech += not result.speech_detected
    audio_s = sum(len(a) for a in audios) / 16000
    latin_idx = [i for i, r in enumerate(refs) if LATIN.search(r)]
    return {
        "config": asdict(config),
        "label": label(config),
        "n": len(refs),
        "wer": round(jiwer.wer(refs, raw_h), 4),
        "cer": round(jiwer.cer(refs, raw_h), 4),
        "wer_corrected": round(jiwer.wer(refs, cor_h), 4),
        "cer_corrected": round(jiwer.cer(refs, cor_h), 4),
        "wer_codeswitch_subset": round(jiwer.wer([refs[i] for i in latin_idx], [raw_h[i] for i in latin_idx]), 4),
        "latin_word_recall": round(latin_recall(refs, raw_h) or 0.0, 4),
        "mean_latency_s": round(float(np.mean(lat)), 3),
        "p95_latency_s": round(float(np.percentile(lat, 95)), 3),
        "rtf": round(float(sum(lat) / audio_s), 3),
        "peak_vram_mb": int(torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else 0,
        "utterances_corrected": changed,
        "no_speech_detected": no_speech,
        "examples": [{"ref": r, "hyp": h} for r, h in list(zip(refs, raw_h))[:5]],
    }


def better(a: dict, b: dict, latency_budget_s: float) -> bool:
    """Lower dev WER (CER breaks ties) while staying usable in a live chat."""

    return a["mean_latency_s"] <= latency_budget_s and (a["wer"], a["cer"]) < (b["wer"], b["cer"])


_LOG_LINE = re.compile(r"^\[dev\] (?P<label>.+?)\s+WER=(?P<wer>[\d.]+) CER=(?P<cer>[\d.]+) lat=(?P<lat>[\d.]+)s")


def seed_from_log(path: Path) -> dict[str, dict]:
    """Reuse dev results printed by an interrupted run (same dev split and seed)."""

    cache: dict[str, dict] = {}
    if not path.exists():
        return cache
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = _LOG_LINE.match(line)
        if match:
            cache[match["label"].strip()] = {
                "label": match["label"].strip(),
                "wer": float(match["wer"]),
                "cer": float(match["cer"]),
                "mean_latency_s": float(match["lat"]),
                "from_log": str(path.name),
            }
    return cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--dev", type=int, default=300)
    parser.add_argument(
        "--latency-budget",
        type=float,
        default=2.0,
        help="max mean seconds per utterance for a setting to be kept (live chat)",
    )
    parser.add_argument("--seed-log", type=Path, default=None, help="reuse dev results of an interrupted run")
    args = parser.parse_args()

    frame = pd.read_parquet(PARQUET)
    order = np.random.default_rng(SEED).permutation(len(frame))
    dev_idx, test_idx = order[: args.dev], order[args.dev :]
    audios = [load_audio(a) for a in frame["audio"]]
    refs = [normalize(t) for t in frame["tun_transcription"]]
    pick = lambda idx: ([audios[i] for i in idx], [refs[i] for i in idx])  # noqa: E731
    dev_a, dev_r = pick(dev_idx)
    test_a, test_r = pick(test_idx)

    asr = WhisperASR(args.model)
    asr.transcribe(dev_a[0], DecodingConfig())  # warm-up (CUDA kernels)

    cache: dict[str, dict] = seed_from_log(args.seed_log) if args.seed_log else {}
    if cache:
        print(f"{len(cache)} résultats dev repris de {args.seed_log}", flush=True)

    def run(config: DecodingConfig) -> dict:
        key = label(config)
        if key not in cache:
            started = time.perf_counter()
            cache[key] = evaluate(asr, dev_a, dev_r, config)
            print(f"[dev] {key:70s} WER={cache[key]['wer']:.4f} CER={cache[key]['cer']:.4f} "
                  f"lat={cache[key]['mean_latency_s']:.2f}s ({time.perf_counter() - started:.0f}s)", flush=True)
        return cache[key]

    stages = []
    best_cfg = APP_BEFORE
    best = run(best_cfg)
    candidates_by_stage = [
        ("langue / anti-répétition", lambda c: [replace(c, language=lang, no_repeat_ngram_size=n) for lang in (None, "ar") for n in (0, 3)]),
        ("taille du faisceau", lambda c: [replace(c, num_beams=b) for b in (1, 5)]),
        ("détection de voix (Silero VAD)", lambda c: [replace(c, use_vad=v) for v in (False, True)]),
        ("amorce de texte (prompt)", lambda c: [replace(c, prompt=p) for p in (None, "codeswitch", "airport")]),
    ]
    for name, make in candidates_by_stage:
        tried, too_slow = [], []
        for cfg in make(best_cfg):
            result = run(cfg)
            tried.append(label(cfg))
            if result["mean_latency_s"] > args.latency_budget:
                too_slow.append(f"{label(cfg)} (WER {result['wer']:.4f}, {result['mean_latency_s']:.2f} s)")
            if better(result, best, args.latency_budget):
                best, best_cfg = result, cfg
        stages.append(
            {
                "stage": name,
                "tried": tried,
                "rejected_too_slow": too_slow,
                "kept": label(best_cfg),
                "dev_wer": best["wer"],
            }
        )
        print(f"==> {name}: garde {label(best_cfg)} (WER dev {best['wer']:.4f})", flush=True)

    print("\nÉvaluation finale sur held-out (une seule fois)...", flush=True)
    final = {
        "avant (app actuelle)": evaluate(asr, test_a, test_r, APP_BEFORE),
        "après (réglages choisis)": evaluate(asr, test_a, test_r, best_cfg),
    }
    for name, res in final.items():
        print(f"[held-out] {name:28s} WER={res['wer']:.4f} CER={res['cer']:.4f} "
              f"WER corrigé={res['wer_corrected']:.4f} lat={res['mean_latency_s']:.2f}s", flush=True)

    DECODING_PATH.parent.mkdir(parents=True, exist_ok=True)
    DECODING_PATH.write_text(
        json.dumps(
            {
                "model_id": args.model,
                "config": asdict(best_cfg),
                "selected_on": f"SLURP-TN dev ({args.dev} utterances, seed {SEED})",
                "dev_wer": best["wer"],
                "heldout_wer": final["après (réglages choisis)"]["wer"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    report = {
        "model_id": args.model,
        "dataset": "Elyadata/SLURP-TN test, shuffled (seed 42) into dev / held-out",
        "dev_size": len(dev_idx),
        "heldout_size": len(test_idx),
        "normalization": "same as src.v2.asr_eval.normalize",
        "latency_budget_s": args.latency_budget,
        "selection": stages,
        "selected_config": asdict(best_cfg),
        "dev_runs": list(cache.values()),
        "heldout": final,
        "notes": [
            "WER/CER are computed on the raw transcript; *_corrected applies the rule-based correction.",
            "The airport prompt and correction target airport vocabulary that SLURP-TN does not contain; "
            "their effect on real airport speech is not measured here.",
            "latin_word_recall measures code-switching: share of Latin-script reference words found verbatim.",
        ],
    }
    write_json(REPORTS_V2 / "asr_tuning.json", report)

    lines = [
        "# STT — réglage du décodage Whisper sur SLURP-TN",
        "",
        f"Modèle : `{args.model}` · dev {len(dev_idx)} énoncés (sélection) · held-out {len(test_idx)} énoncés (mesure finale).",
        "",
        "## Sélection étape par étape (dev)",
        "",
        f"Un réglage n'est gardé que s'il baisse le WER dev **et** reste sous {args.latency_budget:.1f} s par énoncé en moyenne.",
        "",
        "| Étape | Réglage gardé | WER dev | Rejeté car trop lent |",
        "| --- | --- | ---: | --- |",
        *[
            f"| {s['stage']} | `{s['kept']}` | {s['dev_wer']:.4f} | {'; '.join(s['rejected_too_slow']) or '—'} |"
            for s in stages
        ],
        "",
        "## Résultat final (held-out, mesuré une fois)",
        "",
        "| | WER | CER | WER corrigé | WER phrases code-switchées | Rappel mots latins | Latence moy. | p95 | RTF | Pic VRAM |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, r in final.items():
        lines.append(
            f"| {name} | {r['wer']:.4f} | {r['cer']:.4f} | {r['wer_corrected']:.4f} | {r['wer_codeswitch_subset']:.4f} | "
            f"{r['latin_word_recall']:.4f} | {r['mean_latency_s']:.2f} s | {r['p95_latency_s']:.2f} s | {r['rtf']:.3f} | {r['peak_vram_mb']} Mo |"
        )
    (REPORTS_V2 / "asr_tuning.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Sauvé : {DECODING_PATH}, {REPORTS_V2 / 'asr_tuning.json'}", flush=True)


if __name__ == "__main__":
    main()
