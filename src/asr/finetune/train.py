"""Fine-tune Whisper on Tunisian Derja speech.

Kaggle (one T4 or two):

    python -m src.asr.finetune.train --output-dir /kaggle/working/whisper-derja

Quick pipeline check (a few minutes, numbers are meaningless):

    python -m src.asr.finetune.train --smoke --output-dir /kaggle/working/smoke

Kaggle sessions stop after 12 hours. With --push-to-hub the latest checkpoint
is uploaded to a private Hub repo, and --resume picks it up in a new session.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from src.asr.finetune import data
from src.asr.finetune.normalize import clean_text, normalize_for_wer

LANGUAGE = "arabic"  # Whisper has no Tunisian token; the Derja checkpoint uses "ar" too
TASK = "transcribe"


class SpeechCollator:
    """Turns raw audio + label ids into a padded batch.

    Log-mel features are computed here, per batch, instead of being cached.
    """

    def __init__(self, processor, decoder_start_token_id):
        self.processor = processor
        self.decoder_start_token_id = decoder_start_token_id

    def __call__(self, batch):
        features = self.processor.feature_extractor(
            [row["array"] for row in batch],
            sampling_rate=data.SAMPLING_RATE,
            return_tensors="pt",
        ).input_features

        padded = self.processor.tokenizer.pad(
            {"input_ids": [row["labels"] for row in batch]}, return_tensors="pt"
        )
        labels = padded["input_ids"].masked_fill(padded["attention_mask"].ne(1), -100)
        # the model adds the start token itself when shifting labels right
        if labels.shape[1] > 0 and (labels[:, 0] == self.decoder_start_token_id).all():
            labels = labels[:, 1:]
        return {"input_features": features, "labels": labels}


class ClipDataset(torch.utils.data.Dataset):
    """Fixed in-memory eval set, so every evaluation sees the same clips."""

    def __init__(self, clips, tokenizer):
        self.rows = [
            {"array": c["array"], "labels": tokenizer(c["text"]).input_ids}
            for c in clips
        ]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def word_error_rates(refs, hyps):
    import jiwer

    pairs = [(r, h) for r, h in zip(refs, hyps) if r.strip()]
    if not pairs:
        return {}
    refs, hyps = zip(*pairs)
    norm = [(normalize_for_wer(r), normalize_for_wer(h)) for r, h in pairs]
    norm = [(r, h) for r, h in norm if r]
    return {
        "wer": jiwer.wer(list(refs), list(hyps)),
        "cer": jiwer.cer(list(refs), list(hyps)),
        "wer_norm": jiwer.wer([r for r, _ in norm], [h for _, h in norm]),
        "cer_norm": jiwer.cer([r for r, _ in norm], [h for _, h in norm]),
    }


def make_compute_metrics(tokenizer):
    def compute(pred):
        preds = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
        labels = np.where(pred.label_ids == -100, tokenizer.pad_token_id, pred.label_ids)
        preds = np.where(preds == -100, tokenizer.pad_token_id, preds)
        hyps = [clean_text(t) for t in tokenizer.batch_decode(preds, skip_special_tokens=True)]
        refs = [clean_text(t) for t in tokenizer.batch_decode(labels, skip_special_tokens=True)]
        return word_error_rates(refs, hyps)

    return compute


def parse_weights(text):
    if not text:
        return None
    out = {}
    for part in text.split(","):
        name, value = part.split("=")
        out[name.strip()] = float(value)
    return out


def find_resume_checkpoint(output_dir, hub_model_id, token):
    from transformers.trainer_utils import get_last_checkpoint

    if Path(output_dir).is_dir():
        local = get_last_checkpoint(output_dir)
        if local:
            return local
    if hub_model_id:
        from huggingface_hub import snapshot_download

        try:
            path = snapshot_download(
                hub_model_id, allow_patterns=["last-checkpoint/*"], token=token,
                local_dir=str(Path(output_dir) / "hub-resume"),
            )
        except Exception as exc:  # nothing pushed yet, or no access
            print(f"No Hub checkpoint to resume from ({exc.__class__.__name__}).")
            return None
        ckpt = Path(path) / "last-checkpoint"
        if (ckpt / "trainer_state.json").exists():
            return str(ckpt)
    return None


def build_args():
    p = argparse.ArgumentParser(description="Fine-tune Whisper on Tunisian Derja")
    p.add_argument("--base-model", default="openai/whisper-small")
    p.add_argument("--corpora", default="tunisian_asr,tunifra,slurp_tn")
    p.add_argument("--weights", default=None,
                   help="e.g. tunisian_asr=0.7,tunifra=0.15,slurp_tn=0.15")
    p.add_argument("--output-dir", default="models/whisper-small-derja")
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=400)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-per-corpus", type=int, default=150)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-dedupe", action="store_true",
                   help="keep train rows whose sentence also appears in a test split")
    p.add_argument("--no-spec-augment", action="store_true")
    p.add_argument("--push-to-hub", action="store_true")
    p.add_argument("--hub-model-id", default=None, help="e.g. your-user/whisper-small-derja")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="tiny run to check the pipeline")
    return p


def main(argv=None):
    args = build_args().parse_args(argv)
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    if args.smoke:
        args.max_steps, args.eval_every, args.eval_per_corpus = 20, 10, 8
        args.batch_size, args.warmup_steps = 4, 2
        args.push_to_hub = False

    token = os.environ.get("HF_TOKEN")
    names = [n.strip() for n in args.corpora.split(",") if n.strip()]
    unknown = set(names) - set(data.CORPORA)
    if unknown:
        raise SystemExit(f"Unknown corpora {unknown}; choose from {list(data.CORPORA)}")

    processor = WhisperProcessor.from_pretrained(args.base_model, language=LANGUAGE, task=TASK)
    tokenizer = processor.tokenizer
    model = WhisperForConditionalGeneration.from_pretrained(args.base_model)
    model.generation_config.language = LANGUAGE
    model.generation_config.task = TASK
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    model.config.use_cache = False  # needed with gradient checkpointing
    model.config.apply_spec_augment = not args.no_spec_augment

    exclude = frozenset()
    if not args.no_dedupe and not args.smoke:
        print("Collecting test transcripts to keep them out of training...", flush=True)
        exclude = frozenset(data.protected_texts(names, token=token))
        print(f"  {len(exclude)} distinct test sentences protected", flush=True)

    train_ds = data.train_stream(
        names, tokenizer, weights=parse_weights(args.weights), exclude=exclude,
        seed=args.seed, token=token,
    )
    print("Loading validation clips...", flush=True)
    eval_clips = data.load_clips(names, "validation", args.eval_per_corpus, token=token)
    eval_ds = ClipDataset(eval_clips, tokenizer)
    print(f"  {len(eval_ds)} validation clips", flush=True)

    use_cuda = torch.cuda.is_available()
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=max(1, args.batch_size // 2),
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        lr_scheduler_type="linear",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=use_cuda,
        eval_strategy="steps",
        eval_steps=args.eval_every,
        save_strategy="steps",
        save_steps=args.eval_every,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="wer_norm",
        greater_is_better=False,
        predict_with_generate=True,
        generation_max_length=225,
        logging_steps=5 if args.smoke else 25,
        report_to="none",
        dataloader_num_workers=args.num_workers,
        remove_unused_columns=False,
        label_names=["labels"],
        ignore_data_skip=True,  # on resume, don't re-decode thousands of skipped clips
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id,
        hub_strategy="checkpoint",
        hub_private_repo=True,
        hub_token=token,
        seed=args.seed,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=SpeechCollator(processor, model.config.decoder_start_token_id),
        compute_metrics=make_compute_metrics(tokenizer),
        processing_class=processor.feature_extractor,
    )

    resume = None
    if args.resume:
        resume = find_resume_checkpoint(args.output_dir, args.hub_model_id, token)
        print(f"Resuming from: {resume or 'scratch'}", flush=True)

    trainer.train(resume_from_checkpoint=resume)

    final_dir = Path(args.output_dir) / "final"
    trainer.save_model(str(final_dir))
    processor.save_pretrained(str(final_dir))  # tokenizer.json is needed for CTranslate2
    model.generation_config.save_pretrained(str(final_dir))

    metrics = trainer.evaluate()
    (final_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Saved fine-tuned model to {final_dir}")

    if args.push_to_hub:
        trainer.push_to_hub(commit_message="final Derja model")


if __name__ == "__main__":
    main()
