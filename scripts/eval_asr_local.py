"""Compare the current and fine-tuned Derja Whisper models on your own machine.

Run from the repository root:

    pip install -r requirements-asr-finetune.txt
    python scripts/eval_asr_local.py --model ~/Downloads/whisper-small-derja-ct2.zip

--model takes the zip from Drive or the unzipped folder. GPU (NVIDIA) is used
when it works, otherwise CPU in int8 like the app. The report goes to
reports/asr-notimestamps/ (report.md, results.json, samples.csv).
"""

import argparse
import getpass
import os
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CURRENT_MODEL = "TheBiggyBang/whisper-small-tunisian-derja-ct2"


def find_model(path):
    """Accept the Drive zip or a folder; return the folder holding model.bin."""
    path = Path(path).expanduser()
    if path.suffix == ".zip":
        target = path.with_suffix("")
        if not any(target.rglob("model.bin")):
            print(f"Unzipping {path.name}...")
            with zipfile.ZipFile(path) as zf:
                zf.extractall(target)
        path = target
    if not path.exists():
        sys.exit(f"Model not found: {path}")
    hits = [path] if (path / "model.bin").exists() else [p.parent for p in path.rglob("model.bin")]
    if not hits:
        sys.exit(f"No model.bin under {path}. Point --model at the CTranslate2 export.")
    return str(hits[0])


def ensure_token():
    if os.environ.get("HF_TOKEN"):
        return
    try:
        from huggingface_hub import get_token
        token = get_token()  # set by `huggingface-cli login`
    except Exception:
        token = None
    if not token:
        token = getpass.getpass("Hugging Face token (hf_..., input hidden): ").strip()
    if not token:
        sys.exit("A Hugging Face token is needed to download the test sets.")
    os.environ["HF_TOKEN"] = token


def pick_device(requested, model_dir):
    """Use CUDA only if CTranslate2 can actually load a model on it."""
    if requested == "cpu":
        return "cpu"
    import ctranslate2
    from src.asr.finetune.evaluate import preload_cuda_libs

    if ctranslate2.get_cuda_device_count() == 0:
        if requested == "cuda":
            sys.exit("No CUDA device visible to CTranslate2 (check `nvidia-smi`).")
        return "cpu"
    preload_cuda_libs()
    try:
        # loading alone succeeds without cuBLAS/cuDNN; encoding a silent clip
        # is what actually touches them
        import numpy as np
        model = ctranslate2.models.Whisper(model_dir, device="cuda", compute_type="float16")
        silence = ctranslate2.StorageView.from_array(np.zeros((1, 80, 3000), dtype=np.float32))
        model.encode(silence)
        return "cuda"
    except Exception as exc:
        msg = (f"GPU found but CTranslate2 can't use it ({exc}).\n"
               "  Fix: pip install nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*'")
        if requested == "cuda":
            sys.exit(msg)
        print(msg + "\n  Falling back to CPU.")
        return "cpu"


def add_progress():
    """Print a line every 25 clips (the evaluation script itself is silent)."""
    from src.asr.finetune import evaluate

    original = evaluate.transcribe_all

    def with_progress(model_path, clips, device, compute_type, decode):
        start = time.time()

        class Counting(list):
            def __iter__(self):
                for i, clip in enumerate(list.__iter__(self), 1):
                    yield clip
                    if i % 25 == 0 or i == len(self):
                        rate = (time.time() - start) / i
                        left = (len(self) - i) * rate / 60
                        print(f"    {i}/{len(self)} clips, ~{left:.0f} min left", flush=True)

        return original(model_path, Counting(clips), device, compute_type, decode)

    evaluate.transcribe_all = with_progress


def main():
    p = argparse.ArgumentParser(description="Evaluate Derja Whisper models locally")
    p.add_argument("--model", required=True, help="whisper-small-derja-ct2.zip or its folder")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--per-corpus", type=int, default=None,
                   help="test clips per corpus (default 300 on GPU, 100 on CPU)")
    p.add_argument("--profile", default="notimestamps", choices=["app", "notimestamps"])
    p.add_argument("--out", default=str(ROOT / "reports" / "asr-notimestamps"))
    args = p.parse_args()

    model_dir = find_model(args.model)
    ensure_token()
    device = pick_device(args.device, model_dir)
    per_corpus = args.per_corpus or (300 if device == "cuda" else 100)
    print(f"Fine-tuned model: {model_dir}\nDevice: {device}, {per_corpus} clips per corpus, "
          f"profile {args.profile}\n", flush=True)

    add_progress()
    from src.asr.finetune import evaluate
    evaluate.main([
        "--model", f"current={CURRENT_MODEL}",
        "--model", f"finetuned={model_dir}",
        "--per-corpus", str(per_corpus),
        "--profile", args.profile,
        "--device", device,
        "--out", args.out,
    ])


if __name__ == "__main__":
    main()
