"""Score Whisper models on the Derja test splits, all on the same clips.

Decoding uses exactly what src/asr/whisper_adapter.py does in the app
(faster-whisper, language "ar", beam 3, VAD on), so the numbers describe
what a passenger would actually get.

    python -m src.asr.finetune.evaluate \\
        --model current=TheBiggyBang/whisper-small-tunisian-derja-ct2 \\
        --model finetuned=models/whisper-small-derja-ct2 \\
        --per-corpus 300 --out reports/asr

Writes results.json, report.md and samples.csv (every hypothesis, worst
first, for the error analysis section of the report).
"""

import argparse
import csv
import glob
import json
import os
import sys
import time
from pathlib import Path

from src.asr.finetune import data
from src.asr.finetune.normalize import clean_text, normalize_for_wer

# "app": same settings as WhisperAdapter.transcribe.
# "notimestamps": decodes the way the model was fine-tuned (no timestamp
# tokens) and lets faster-whisper retry at a higher temperature when the
# output looks like a repetition loop (compression ratio > 2.4).
PROFILES = {
    "app": dict(language="ar", task="transcribe", beam_size=3, temperature=0.0,
                vad_filter=True, condition_on_previous_text=False),
    "notimestamps": dict(language="ar", task="transcribe", beam_size=3,
                         temperature=[0.0, 0.2, 0.4, 0.6], vad_filter=True,
                         condition_on_previous_text=False, without_timestamps=True),
}


def preload_cuda_libs():
    """Help CTranslate2 find cuDNN/cuBLAS from the pip nvidia-* wheels.

    On Kaggle/Colab these come with PyTorch but aren't on the loader path,
    which makes faster-whisper fail on GPU with 'libcudnn... not found'.
    """
    import ctypes

    for pattern in ("nvidia/cublas/lib/libcublas*.so*", "nvidia/cudnn/lib/libcudnn*.so*"):
        for base in sys.path:
            for lib in sorted(glob.glob(os.path.join(base, pattern))):
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def score(rows):
    import jiwer

    refs = [r["reference"] for r in rows if r["reference"]]
    hyps = [r["hypothesis"] for r in rows if r["reference"]]
    norm = [(normalize_for_wer(r), normalize_for_wer(h)) for r, h in zip(refs, hyps)]
    norm = [(r, h) for r, h in norm if r]
    return {
        "clips": len(refs),
        "wer": round(jiwer.wer(refs, hyps), 4),
        "cer": round(jiwer.cer(refs, hyps), 4),
        "wer_norm": round(jiwer.wer([r for r, _ in norm], [h for _, h in norm]), 4),
        "cer_norm": round(jiwer.cer([r for r, _ in norm], [h for _, h in norm]), 4),
    }


def transcribe_all(model_path, clips, device, compute_type, decode):
    from faster_whisper import WhisperModel

    model = WhisperModel(model_path, device=device, compute_type=compute_type)
    rows = []
    for clip in clips:
        start = time.perf_counter()
        segments, _ = model.transcribe(clip["array"], **decode)
        text = clean_text(" ".join(s.text.strip() for s in segments))
        rows.append({
            "source": clip["source"],
            "reference": clip["text"],
            "hypothesis": text,
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
        })
    return rows


def markdown(results, names):
    lines = ["| Model | Corpus | Clips | WER | WER (normalized) | CER (normalized) |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for label, res in results.items():
        for corpus in names + ["all"]:
            m = res["metrics"].get(corpus)
            if m:
                lines.append(
                    f"| {label} | {corpus} | {m['clips']} | {m['wer']:.1%} | "
                    f"{m['wer_norm']:.1%} | {m['cer_norm']:.1%} |"
                )
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare Whisper models on Derja test sets")
    p.add_argument("--model", action="append", required=True,
                   help="label=path_or_hub_id of a CTranslate2 model; repeat to compare")
    p.add_argument("--corpora", default="tunisian_asr,tunifra,slurp_tn")
    p.add_argument("--split", default="test")
    p.add_argument("--per-corpus", type=int, default=300)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--compute-type", default=None,
                   help="default float16 on GPU, int8 on CPU (as in the app)")
    p.add_argument("--profile", default="app", choices=sorted(PROFILES),
                   help="decoding settings; 'notimestamps' matches how the model was trained")
    p.add_argument("--out", default="reports/asr")
    args = p.parse_args(argv)

    names = [n.strip() for n in args.corpora.split(",") if n.strip()]
    models = dict(m.split("=", 1) for m in args.model)

    device = args.device
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    if device == "cuda":
        preload_cuda_libs()
    compute_type = args.compute_type or ("float16" if device == "cuda" else "int8")

    print(f"Loading {args.per_corpus} {args.split} clips per corpus...", flush=True)
    clips = data.load_clips(names, args.split, args.per_corpus, token=os.environ.get("HF_TOKEN"))
    print(f"  {len(clips)} clips", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results, samples = {}, []
    for label, path in models.items():
        print(f"Transcribing with {label} ({path}) on {device}/{compute_type}, profile {args.profile}...", flush=True)
        rows = transcribe_all(path, clips, device, compute_type, PROFILES[args.profile])
        metrics = {n: score([r for r in rows if r["source"] == n]) for n in names
                   if any(r["source"] == n for r in rows)}
        metrics["all"] = score(rows)
        latency = sorted(r["latency_ms"] for r in rows)
        results[label] = {"model": path, "device": device, "compute_type": compute_type,
                          "profile": args.profile,
                          "median_latency_ms": latency[len(latency) // 2],
                          "metrics": metrics}
        for r in rows:
            r["model"] = label
            ref, hyp = normalize_for_wer(r["reference"]), normalize_for_wer(r["hypothesis"])
            r["wer_norm"] = round(score([{"reference": ref, "hypothesis": hyp}])["wer"], 3) if ref else None
        samples.extend(rows)
        print(json.dumps(metrics["all"]), flush=True)

    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    (out / "report.md").write_text(markdown(results, names), encoding="utf-8")
    samples.sort(key=lambda r: -(r["wer_norm"] or 0))
    with open(out / "samples.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["model", "source", "wer_norm", "reference",
                                          "hypothesis", "latency_ms"])
        w.writeheader()
        w.writerows(samples)
    print(markdown(results, names))
    print(f"Reports in {out}/")


if __name__ == "__main__":
    main()
