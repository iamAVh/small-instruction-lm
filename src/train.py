"""Training entry point for both options.

    python -m src.train                          # Option B: fine-tune distilgpt2
    python -m src.train --option A               # Option A: minGPT from scratch
    python -m src.train --use-lora               # Option B with LoRA adapters

Every setting lives in the CONFIG block below and is overridable from the command
line, so a run is reproducible from a single line in the README. Loss is logged to
stdout every ``logging_steps`` optimiser steps and the full history is written to
``reports/`` so the training curve can be regenerated without re-running training.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

from .data.build import DataCollatorForCausalLM, FilterConfig, build_datasets
from .data.load import DOLLY_REPO, load_normalised
from .model.build import (
    DEFAULT_BASE_MODEL,
    build_finetune_model,
    build_scratch_model,
    build_tokenizer,
    parameter_summary,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    # --- what to train -----------------------------------------------------
    option: str = "B"                       # "B" = fine-tune, "A" = from scratch
    base_model: str = DEFAULT_BASE_MODEL    # Option B only
    scratch_size: str = "gpt-mini"          # Option A only: gpt-micro | gpt-mini

    # --- data --------------------------------------------------------------
    dataset_name: str = DOLLY_REPO
    max_length: int = 512
    val_fraction: float = 0.05
    mask_prompt: bool = True                # loss on the response only
    min_response_chars: int = 1

    # --- optimisation ------------------------------------------------------
    epochs: float = 3.0
    batch_size: int = 16
    grad_accum_steps: int = 1
    learning_rate: float = 5e-5             # overridden per-option below
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    max_grad_norm: float = 1.0

    # --- LoRA (Option B, optional) ----------------------------------------
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(default_factory=lambda: ["c_attn", "c_proj"])

    # --- logging / checkpointing ------------------------------------------
    output_dir: str = "artifacts/finetune"
    reports_dir: str = "reports"
    run_name: str = "finetune"
    logging_steps: int = 25
    eval_steps: int = 200
    save_total_limit: int = 2

    # --- runtime -----------------------------------------------------------
    seed: int = 42
    bf16: bool = True                       # Blackwell has native bf16
    dataloader_workers: int = 4

    def apply_option_defaults(self, explicit: set[str]) -> None:
        """Per-option defaults, applied only where the user did not say otherwise.

        A randomly-initialised model needs a much larger learning rate and many more
        passes than a pretrained one; using one shared default would quietly cripple
        whichever option it was not tuned for.
        """
        if self.option == "A":
            if "learning_rate" not in explicit:
                self.learning_rate = 3e-4
            if "epochs" not in explicit:
                self.epochs = 8.0
            if "output_dir" not in explicit:
                self.output_dir = "artifacts/scratch"
            if "run_name" not in explicit:
                self.run_name = "scratch"
        elif self.use_lora:
            if "learning_rate" not in explicit:
                self.learning_rate = 3e-4   # adapters tolerate (and need) a higher LR
            if "output_dir" not in explicit:
                self.output_dir = "artifacts/lora"
            if "run_name" not in explicit:
                self.run_name = "lora"


class LossLogger(TrainerCallback):
    """Mirror losses to stdout and keep the history for the training-curve plot."""

    def __init__(self) -> None:
        self.history: list[dict] = []
        self._t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        record = {"step": state.global_step, "elapsed_s": round(time.time() - self._t0, 1)}
        record.update({k: v for k, v in logs.items() if isinstance(v, (int, float))})
        self.history.append(record)

        if "loss" in logs:
            ppl = math.exp(min(logs["loss"], 20))
            print(
                f"  step {state.global_step:>5} | train loss {logs['loss']:.4f} "
                f"| ppl {ppl:8.2f} | lr {logs.get('learning_rate', 0):.2e} "
                f"| {record['elapsed_s']:.0f}s",
                flush=True,
            )
        if "eval_loss" in logs:
            ppl = math.exp(min(logs["eval_loss"], 20))
            print(
                f"  step {state.global_step:>5} | VAL   loss {logs['eval_loss']:.4f} "
                f"| ppl {ppl:8.2f}",
                flush=True,
            )


def parse_args() -> tuple[TrainConfig, set[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--option", choices=["A", "B"], default=None)
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--scratch-size", choices=["gpt-micro", "gpt-mini"], default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--val-fraction", type=float, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--logging-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--use-lora", action="store_true", default=None)
    parser.add_argument("--no-mask-prompt", action="store_true", default=None)
    parser.add_argument("--max-train-samples", type=int, default=None,
                        help="cap the training set; for quick smoke runs")
    args = parser.parse_args()

    cfg = TrainConfig()
    explicit: set[str] = set()
    mapping = {
        "option": "option", "base_model": "base_model", "scratch_size": "scratch_size",
        "epochs": "epochs", "batch_size": "batch_size", "learning_rate": "learning_rate",
        "max_length": "max_length", "val_fraction": "val_fraction",
        "output_dir": "output_dir", "run_name": "run_name",
        "logging_steps": "logging_steps", "seed": "seed", "use_lora": "use_lora",
    }
    for arg_name, cfg_name in mapping.items():
        value = getattr(args, arg_name)
        if value is not None:
            setattr(cfg, cfg_name, value)
            explicit.add(cfg_name)
    if args.no_mask_prompt:
        cfg.mask_prompt = False
        explicit.add("mask_prompt")

    cfg.apply_option_defaults(explicit)
    return cfg, {"max_train_samples": args.max_train_samples}


def main() -> None:
    cfg, extra = parse_args()
    set_seed(cfg.seed)

    output_dir = REPO_ROOT / cfg.output_dir
    reports_dir = REPO_ROOT / cfg.reports_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"RUN: {cfg.run_name}  (option {cfg.option})")
    print("=" * 72)
    print(json.dumps(asdict(cfg), indent=2))
    n_gpu = torch.cuda.device_count()
    print(f"\nvisible GPUs: {n_gpu}"
          + (f" ({torch.cuda.get_device_name(0)})" if n_gpu else " -- running on CPU"))

    # --- data -------------------------------------------------------------
    print("\n[1/4] building data pipeline ...")
    tokenizer = build_tokenizer(cfg.base_model)
    raw = load_normalised(cfg.dataset_name)
    prepared = build_datasets(
        raw,
        tokenizer,
        cfg=FilterConfig(
            min_response_chars=cfg.min_response_chars, max_length=cfg.max_length
        ),
        val_fraction=cfg.val_fraction,
        seed=cfg.seed,
        mask_prompt=cfg.mask_prompt,
    )
    stats = prepared.stats
    print(json.dumps(stats.as_dict(), indent=2))

    train_ds = prepared.train
    if extra["max_train_samples"]:
        train_ds = train_ds.select(range(min(extra["max_train_samples"], len(train_ds))))
        print(f"  (capped training set to {len(train_ds)} rows)")

    (reports_dir / f"{cfg.run_name}_data_stats.json").write_text(
        json.dumps(stats.as_dict(), indent=2)
    )

    # --- model ------------------------------------------------------------
    print("\n[2/4] building model ...")
    if cfg.option == "A":
        model = build_scratch_model(
            cfg.scratch_size, tokenizer, block_size=cfg.max_length
        )
    else:
        model = build_finetune_model(
            cfg.base_model,
            tokenizer,
            use_lora=cfg.use_lora,
            lora_r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            lora_target_modules=cfg.lora_target_modules,
        )
    params = parameter_summary(model)
    print(f"  parameters: {params['total']:,} total, "
          f"{params['trainable']:,} trainable ({params['trainable_pct']}%)")

    # --- train ------------------------------------------------------------
    print("\n[3/4] training ...")
    use_bf16 = cfg.bf16 and torch.cuda.is_available()

    # warmup_ratio is deprecated from v5.2, so the step count is derived here instead.
    steps_per_epoch = math.ceil(
        len(train_ds) / (cfg.batch_size * cfg.grad_accum_steps)
    )
    total_steps = max(1, int(steps_per_epoch * cfg.epochs))
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    print(f"  ~{total_steps} optimiser steps ({steps_per_epoch}/epoch), "
          f"{warmup_steps} warmup")

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum_steps,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_steps=warmup_steps,
        lr_scheduler_type=cfg.lr_scheduler_type,
        max_grad_norm=cfg.max_grad_norm,
        logging_steps=cfg.logging_steps,
        eval_strategy="steps",          # transformers v5 spelling
        eval_steps=cfg.eval_steps,
        save_strategy="epoch",
        save_total_limit=cfg.save_total_limit,
        bf16=use_bf16,
        seed=cfg.seed,
        data_seed=cfg.seed,
        dataloader_num_workers=cfg.dataloader_workers,
        report_to="none",
        logging_first_step=True,
    )

    logger = LossLogger()
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=prepared.validation,
        data_collator=DataCollatorForCausalLM(tokenizer),
        processing_class=tokenizer,     # transformers v5 spelling
        callbacks=[logger],
    )

    train_result = trainer.train()

    # --- save + report ----------------------------------------------------
    print("\n[4/4] saving and evaluating ...")
    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"  checkpoint -> {final_dir}")

    eval_metrics = trainer.evaluate()
    train_loss = train_result.metrics.get("train_loss", float("nan"))
    val_loss = eval_metrics.get("eval_loss", float("nan"))

    summary = {
        "run_name": cfg.run_name,
        "option": cfg.option,
        "config": asdict(cfg),
        "parameters": params,
        "data_stats": stats.as_dict(),
        "final_train_loss": train_loss,
        "final_val_loss": val_loss,
        "train_perplexity": math.exp(min(train_loss, 20)),
        "val_perplexity": math.exp(min(val_loss, 20)),
        "checkpoint": str(final_dir),
        "history": logger.history,
    }
    (reports_dir / f"{cfg.run_name}_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 72)
    print(f"  final train loss : {train_loss:.4f}  (ppl {summary['train_perplexity']:.2f})")
    print(f"  final val   loss : {val_loss:.4f}  (ppl {summary['val_perplexity']:.2f})")
    print(f"  summary          -> {reports_dir / f'{cfg.run_name}_summary.json'}")
    print("=" * 72)


if __name__ == "__main__":
    main()
