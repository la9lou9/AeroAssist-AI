"""Kaggle GPU SFT script for Qwen/Qwen3.5-0.8B on AeroAssist Darija 6000."""

import json
import math
import subprocess
import sys
import time
from pathlib import Path

subprocess.check_call(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "--upgrade",
        "transformers>=4.51.0",
        "peft>=0.13.0",
        "accelerate>=1.0.0",
        "sacrebleu",
        "rouge-score",
    ]
)

import torch
from peft import LoraConfig, TaskType, get_peft_model
from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU, CHRF
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

MODEL_ID = "Qwen/Qwen3.5-0.8B"
EPOCHS = 3.0
BATCH_SIZE = 2
GRAD_ACCUM = 4
MAX_LENGTH = 512
LR = 2e-4
LORA_R = 8
LORA_ALPHA = 16
EVAL_GEN_LIMIT = 50


def find_data_dir() -> Path:
    for p in Path("/kaggle/input").rglob("train.jsonl"):
        return p.parent
    raise FileNotFoundError("Could not locate train.jsonl under /kaggle/input")


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class SFTChatDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_len: int):
        self.samples = []
        self.skipped = 0
        for row in rows:
            messages = row.get("messages", [])
            if len(messages) < 2 or messages[-1].get("role") != "assistant":
                self.skipped += 1
                continue
            full_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            prompt_text = tokenizer.apply_chat_template(
                messages[:-1], tokenize=False, add_generation_prompt=True
            )
            full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            answer_ids = full_ids[len(prompt_ids) :]
            if not answer_ids:
                self.skipped += 1
                continue
            if len(full_ids) > max_len:
                budget_prompt = max(64, max_len - len(answer_ids))
                if len(prompt_ids) > budget_prompt:
                    head = budget_prompt // 2
                    tail = budget_prompt - head
                    prompt_ids = prompt_ids[:head] + prompt_ids[-tail:]
                full_ids = (prompt_ids + answer_ids)[:max_len]
            prompt_len = min(len(prompt_ids), len(full_ids))
            if prompt_len >= len(full_ids):
                self.skipped += 1
                continue
            self.samples.append(
                {
                    "input_ids": full_ids,
                    "attention_mask": [1] * len(full_ids),
                    "labels": [-100] * prompt_len + full_ids[prompt_len:],
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU not enabled on Kaggle kernel")

    data_dir = find_data_dir()
    print("Using data_dir:", data_dir)
    train_rows = read_jsonl(data_dir / "train.jsonl")
    val_rows = read_jsonl(data_dir / "validation.jsonl")
    test_rows = read_jsonl(data_dir / "test.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = SFTChatDataset(train_rows, tokenizer, MAX_LENGTH)
    val_ds = SFTChatDataset(val_rows, tokenizer, MAX_LENGTH)
    test_ds = SFTChatDataset(test_rows, tokenizer, MAX_LENGTH)
    print(
        f"Datasets: train={len(train_ds)} (skipped={train_ds.skipped}), "
        f"val={len(val_ds)}, test={len(test_ds)}"
    )

    torch.cuda.reset_peak_memory_stats()
    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to("cuda")
    model.config.use_cache = False

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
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

    out_dir = Path("/kaggle/working/qwen35-0.8b-darija-lora")
    training_args = TrainingArguments(
        output_dir="/tmp/qwen_checkpoints",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        save_total_limit=1,
        report_to="none",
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

    model.eval()
    predictions, references, examples = [], [], []
    with torch.no_grad():
        for row in test_rows[:EVAL_GEN_LIMIT]:
            messages = row["messages"]
            prompt_text = tokenizer.apply_chat_template(
                messages[:-1], tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
            out_ids = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            pred = tokenizer.decode(
                out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
            ).strip()
            ref = messages[-1]["content"].strip()
            predictions.append(pred)
            references.append(ref)
            if len(examples) < 15:
                user_q = next(
                    (m["content"] for m in reversed(messages[:-1]) if m["role"] == "user"), ""
                )
                examples.append({"user": user_q, "reference": ref, "prediction": pred})

    bleu = BLEU().corpus_score(predictions, [references]).score
    chrf = CHRF().corpus_score(predictions, [references]).score
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    rouge_l = sum(
        scorer.score(ref, pred)["rougeL"].fmeasure for ref, pred in zip(references, predictions)
    ) / max(1, len(predictions))

    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    report = {
        "model": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "bfloat16" if use_bf16 else "float16",
        "config": {
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "batch_size": BATCH_SIZE,
            "grad_accum": GRAD_ACCUM,
            "max_length": MAX_LENGTH,
            "epochs": EPOCHS,
            "lr": LR,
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
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
        "generation": {
            "evaluated_rows": len(predictions),
            "bleu": bleu,
            "chrf": chrf,
            "rouge_l_mean": rouge_l,
            "examples": examples,
        },
    }
    Path("/kaggle/working/nlg_qwen35_kaggle.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("DONE! Report:", json.dumps({k: v for k, v in report.items() if k != "generation"}, indent=2))


if __name__ == "__main__":
    main()
