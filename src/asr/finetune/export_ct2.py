"""Convert the fine-tuned model to CTranslate2, the format faster-whisper loads.

    python -m src.asr.finetune.export_ct2 models/whisper-small-derja/final models/whisper-small-derja-ct2

The output folder is a drop-in replacement for the current Derja checkpoint:

    AEROASSIST_ASR_MODEL=models/whisper-small-derja-ct2 python -m src.asr.cli --file sample.wav
"""

import argparse
import shutil
from pathlib import Path


def export(model_dir, output_dir, quantization="float16", force=True):
    from ctranslate2.converters import TransformersConverter

    model_dir, output_dir = Path(model_dir), Path(output_dir)
    copy = [f for f in ("tokenizer.json", "preprocessor_config.json")
            if (model_dir / f).exists()]
    if "tokenizer.json" not in copy:
        raise SystemExit(f"{model_dir}/tokenizer.json missing; faster-whisper needs it.")
    TransformersConverter(str(model_dir), copy_files=copy).convert(
        str(output_dir), quantization=quantization, force=force
    )
    # keep the language/task defaults next to the weights for reference
    gen = model_dir / "generation_config.json"
    if gen.exists():
        shutil.copy(gen, output_dir / "generation_config.json")
    return output_dir


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model_dir")
    p.add_argument("output_dir")
    p.add_argument("--quantization", default="float16",
                   help="float16 keeps quality; faster-whisper can still load it as int8 on CPU")
    args = p.parse_args(argv)
    out = export(args.model_dir, args.output_dir, args.quantization)
    print(f"CTranslate2 model written to {out}")


if __name__ == "__main__":
    main()
