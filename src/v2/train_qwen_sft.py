"""Fine-tune Qwen2.5-0.5B-Instruct with 16-bit LoRA on the AeroAssist SFT dataset.

Configured for a 4 GB VRAM GPU (RTX 3050 Ti, CUDA 11.8, PyTorch 2.1.2,
Transformers 4.44.2, PEFT 0.12.0):
  - LoRA rank=8, alpha=16
  - batch_size=1, gradient_accumulation=8, max_length=512
  - epochs=3, lr=2e-4, fp16=True, gradient_checkpointing=True

Usage::

    python -m src.v2.train_qwen_sft --smoke
    python -m src.v2.train_qwen_sft
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

from src.v2.data import MODELS_V2, REPORTS_V2, ROOT, read_jsonl, write_json

DEFAULT_SFT_DIR = ROOT / "data" / "sft_6000"
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_OUT = MODELS_V2 / "nlg" / "qwen25-0.5b-darija-lora"


class SFTChatDataset(Dataset):
    """Tokenize chat messages and mask non-assistant tokens with -100."""

    def __init__(self, rows: list[dict], tokenizer, max_length: int = 512):
        self.samples: list[dict[str, list[int]]] = []
        skipped = 0
        for row in rows:
            messages = row.get("messages", [])
            if len(messages) < 2 or messages[-1].get("role") != "assistant":
                skipped += 1
                continue
            prompt_messages = messages[:-1]
            full_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            prompt_text = tokenizer.apply_chat_template(
                prompt_messages, tokenize=False, add_generation_prompt=True
            )
            full_ids = tokenizer(
                full_text, add_special_tokens=False
            )["input_ids"]
            prompt_ids = tokenizer(
                prompt_text, add_special_tokens=False
            )["input_ids"]
            answer_ids = full_ids[len(prompt_ids) :]
            if not answer_ids:
                skipped += 1
                continue

            if len(full_ids) > max_length:
                # Keep the full assistant answer and trim excess context from the prompt.
                budget_prompt = max(64, max_length - len(answer_ids))
                if len(prompt_ids) > budget_prompt:
                    head = budget_prompt // 2
                    tail = budget_prompt - head
                    prompt_ids = prompt_ids[:head] + prompt_ids[-tail:]
                full_ids = (prompt_ids + answer_ids)[:max_length]

            prompt_len = min(len(prompt_ids), len(full_ids))
            if prompt_len >= len(full_ids):
                skipped += 1
                continue
            labels = [-100] * prompt_len + full_ids[prompt_len:]
            self.samples.append(
                {
                    "input_ids": full_ids,
                    "attention_mask": [1] * len(full_ids),
                    "labels": labels,
                }
            )
        self.skipped = skipped

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.samples[index]


@torch.no_grad()
def generate_samples(
    model,
    tokenizer,
    rows: list[dict],
    limit: int = 50,
    max_new_tokens: int = 128,
) -> dict:
    model.eval()
    device = next(model.parameters()).device
    predictions: list[str] = []
    references: list[str] = []
    examples: list[dict] = []

    for row in rows[:limit]:
        messages = row["messages"]
        prompt_text = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        ref = messages[-1]["content"].strip()
        predictions.append(pred)
        references.append(ref)
        if len(examples) < 15:
            user_q = next((m["content"] for m in reversed(messages[:-1]) if m["role"] == "user"), "")
            examples.append({"user": user_q, "reference": ref, "prediction": pred})

    metrics: dict = {"evaluated_rows": len(predictions), "examples": examples}
    try:
        from rouge_score import rouge_scorer
        from sacrebleu.metrics import BLEU, CHRF

        bleu = BLEU().corpus_score(predictions, [references]).score
        chrf = CHRF().corpus_score(predictions, [references]).score
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
        rouge_l = sum(
            scorer.score(ref, pred)["rougeL"].fmeasure
            for ref, pred in zip(references, predictions)
        ) / max(1, len(predictions))
        metrics.update({"bleu": bleu, "chrf": chrf, "rouge_l_mean": rouge_l})
    except Exception as error:
        metrics["metric_warning"] = str(error)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--sft-dir", type=Path, default=DEFAULT_SFT_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--reports", type=Path, default=REPORTS_V2)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--eval-gen-limit", type=int, default=50)
    parser.add_argument("--smoke", action="store_true", help="Quick 1-epoch test on 120 rows")
    args = parser.parse_args()

    if args.smoke:
        args.epochs = 1.0
        args.limit_train = 120
        args.eval_gen_limit = 10

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Qwen LoRA fine-tuning")

    train_rows = read_jsonl(args.sft_dir / "train.jsonl")
    val_rows = read_jsonl(args.sft_dir / "validation.jsonl")
    test_rows = read_jsonl(args.sft_dir / "test.jsonl")
    if args.limit_train:
        train_rows = train_rows[: args.limit_train]
        val_rows = val_rows[: min(100, len(val_rows))]
        test_rows = test_rows[: min(100, len(test_rows))]

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = SFTChatDataset(train_rows, tokenizer, max_length=args.max_length)
    val_ds = SFTChatDataset(val_rows, tokenizer, max_length=args.max_length)
    test_ds = SFTChatDataset(test_rows, tokenizer, max_length=args.max_length)
    print(
        f"Datasets ready: train={len(train_ds)} (skipped={train_ds.skipped}), "
        f"val={len(val_ds)}, test={len(test_ds)}"
    )

    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
    ).to("cuda")
    model.config.use_cache = False
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    args.out.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(args.out / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        fp16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=25,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        save_total_limit=1,
        report_to="none",
        dataloader_pin_memory=False,
    )

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, model=model, padding=True, label_pad_token_id=-100
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    started = time.perf_counter()
    train_result = trainer.train()
    train_seconds = time.perf_counter() - started

    eval_val = trainer.evaluate(val_ds)
    eval_test = trainer.evaluate(test_ds)
    gen_metrics = generate_samples(model, tokenizer, test_rows, limit=args.eval_gen_limit)

    model.save_pretrained(str(args.out))
    tokenizer.save_pretrained(str(args.out))
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

    report = {
        "model": args.model,
        "adapter_path": str(args.out),
        "config": {
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "max_length": args.max_length,
            "epochs": args.epochs,
            "lr": args.lr,
            "fp16": True,
            "gradient_checkpointing": True,
        },
        "train_rows": len(train_ds),
        "val_rows": len(val_ds),
        "test_rows": len(test_ds),
        "train_seconds": round(train_seconds, 2),
        "train_loss": train_result.training_loss,
        "val_loss": eval_val["eval_loss"],
        "val_perplexity": math.exp(min(20.0, eval_val["eval_loss"])),
        "test_loss": eval_test["eval_loss"],
        "test_perplexity": math.exp(min(20.0, eval_test["eval_loss"])),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "generation": gen_metrics,
    }
    report_path = args.reports / ("nlg_qwen_lora_smoke.json" if args.smoke else "nlg_qwen_lora.json")
    write_json(report_path, report)
    print(f"Saved adapter: {args.out}")
    print(f"Saved report:  {report_path}")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "generation"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
