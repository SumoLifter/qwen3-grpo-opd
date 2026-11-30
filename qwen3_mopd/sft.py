from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from .prompting import SYSTEM_PROMPTS


class TokenizedSFTDataset:
    def __init__(self, features: list[dict[str, list[int]]]) -> None:
        self.features = features

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.features[index]


class SFTCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_length = max(len(feature["input_ids"]) for feature in features)
        input_ids = []
        labels = []
        attention_mask = []
        for feature in features:
            padding = max_length - len(feature["input_ids"])
            input_ids.append(feature["input_ids"] + [self.pad_token_id] * padding)
            labels.append(feature["labels"] + [-100] * padding)
            attention_mask.append([1] * len(feature["input_ids"]) + [0] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def load_tokenized_dataset(
    path: str | Path,
    *,
    tokenizer,
    max_length: int,
    limit: int | None = None,
) -> tuple[TokenizedSFTDataset, dict[str, Any]]:
    features = []
    domains: Counter[str] = Counter()
    lengths = []
    skipped_long = 0
    skipped_special_tokens = 0
    with Path(path).open(encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, 1):
            if limit is not None and line_number > limit:
                break
            if not line.strip():
                continue
            record = json.loads(line)
            domain = record["domain"]
            if domain not in SYSTEM_PROMPTS:
                raise ValueError(f"{path}:{line_number}: unsupported domain {domain}")
            prompt = record["prompt"]
            response = record["response"]
            if not isinstance(prompt, str) or not isinstance(response, str):
                raise ValueError(f"{path}:{line_number}: prompt and response must be strings")
            if "<|im_start|>" in response or "<|im_end|>" in response:
                skipped_special_tokens += 1
                continue
            prompt_text = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM_PROMPTS[domain]},
                    {"role": "user", "content": prompt},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            response_ids = tokenizer(
                response + "<|im_end|>\n", add_special_tokens=False
            )["input_ids"]
            input_ids = prompt_ids + response_ids
            if len(input_ids) > max_length:
                skipped_long += 1
                continue
            features.append(
                {
                    "input_ids": input_ids,
                    "labels": [-100] * len(prompt_ids) + response_ids,
                }
            )
            domains[domain] += 1
            lengths.append(len(input_ids))
    if not features:
        raise ValueError(f"{path}: no usable SFT samples")
    stats = {
        "path": str(path),
        "samples": len(features),
        "domains": dict(domains),
        "skipped_long": skipped_long,
        "skipped_special_tokens": skipped_special_tokens,
        "max_length": max(lengths),
        "mean_length": sum(lengths) / len(lengths),
        "response_tokens": sum(
            sum(label != -100 for label in feature["labels"]) for feature in features
        ),
    }
    return TokenizedSFTDataset(features), stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Full-parameter Qwen SFT with validation early stopping")
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", help="defaults to --model")
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-eval-samples", type=int)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume")
    args = parser.parse_args(argv)
    if args.eval_steps != args.save_steps:
        parser.error("--eval-steps and --save-steps must match for best-checkpoint selection")
    if args.max_train_samples is not None and args.max_train_samples < 1:
        parser.error("--max-train-samples must be positive")
    if args.max_eval_samples is not None and args.max_eval_samples < 1:
        parser.error("--max-eval-samples must be positive")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = [path for path in output_dir.iterdir() if path.name != "train.log"]
    if existing and not args.resume:
        raise ValueError(f"output directory is not empty: {output_dir}")

    started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model, use_fast=True)
    train_dataset, train_stats = load_tokenized_dataset(
        args.train,
        tokenizer=tokenizer,
        max_length=args.max_length,
        limit=args.max_train_samples,
    )
    eval_dataset, eval_stats = load_tokenized_dataset(
        args.validation,
        tokenizer=tokenizer,
        max_length=args.max_length,
        limit=args.max_eval_samples,
    )
    run_config = {
        "created_at": datetime.now().astimezone().isoformat(),
        "arguments": vars(args),
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "train_stats": train_stats,
        "eval_stats": eval_stats,
        "chat_template": "model tokenizer with enable_thinking=false",
        "optimizer": "adamw_torch_fused with BF16 states" if torch.cuda.get_device_capability()[0] >= 8 else "adafactor with FP16 AMP, fp32 master weights",
        "scheduler": "cosine",
        "max_grad_norm": 1.0,
    }
    output_dir.joinpath("run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(run_config, ensure_ascii=False), flush=True)

    # V100 (sm_70) has no BF16 and FlashAttention 2 needs sm_80+; fall back to
    # FP16 AMP. Weights must stay fp32 in that path: GradScaler.unscale_
    # rejects fp16 gradients produced from fp16 master weights.
    use_bf16 = torch.cuda.get_device_capability()[0] >= 8
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float32,
        attn_implementation="flash_attention_2" if use_bf16 else "sdpa",
    )
    model.config.use_cache = False
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        # V100 fp16 path uses Adafactor: fp32 master weights + AdamW states need
        # ~30G and OOM on 32G cards; Adafactor's factored state fits comfortably.
        optim="adamw_torch_fused" if use_bf16 else "adafactor",
        bf16=use_bf16,
        fp16=not use_bf16,
        tf32=use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_safetensors=True,
        report_to=[],
        disable_tqdm=True,
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=SFTCollator(tokenizer.pad_token_id),
        callbacks=[EarlyStoppingCallback(args.early_stopping_patience)],
    )
    train_result = trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    trainer.save_metrics("train", train_result.metrics)
    final_eval = trainer.evaluate()
    trainer.save_metrics("eval", final_eval)
    trainer.save_state()
    summary = {
        "wall_seconds": time.monotonic() - started,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "train_metrics": train_result.metrics,
        "final_eval": final_eval,
    }
    output_dir.joinpath("run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
