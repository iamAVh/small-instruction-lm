"""Post-training quantisation: size vs quality.

Loads the same checkpoint at three precisions and measures what each costs and what
each buys:

    bf16   the baseline this model was trained and evaluated at
    int8   bitsandbytes LLM.int8() -- 8-bit weights with fp16 outlier channels
    int4   bitsandbytes NF4 -- 4-bit normal-float weights, double-quantised

Quality is validation perplexity over the same held-out split used everywhere else in
this project, so the numbers are directly comparable to the headline results rather
than being a separate scale.

A caveat worth stating plainly: 82M parameters is *small*. Quantisation exists to make
large models fit where they otherwise would not, and at this size the absolute saving
is a couple of hundred megabytes -- not the difference between running and not running.
The interesting output here is the shape of the quality/size trade-off curve, which is
what would transfer to a model where it actually matters.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from ..data.build import FilterConfig, build_datasets
from ..data.load import DOLLY_REPO, load_normalised
from ..generate import GenerationSettings, generate_for_instruction
from ..model.build import build_tokenizer
from .metrics import evaluate_perplexity

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

DEMO_INSTRUCTION = "Give three tips for learning to cook."


def _load(checkpoint: str, mode: str):
    """Load the checkpoint at the requested precision."""
    if mode == "bf16":
        return AutoModelForCausalLM.from_pretrained(
            checkpoint, dtype=torch.bfloat16, device_map={"": 0}
        )
    # `dtype` must be passed for the quantised modes too. bitsandbytes only replaces
    # nn.Linear layers; everything it leaves alone -- crucially the 39M-parameter
    # embedding table -- keeps whatever dtype the load used, and that defaults to
    # fp32. Omitting it makes "int8" larger than bf16, measuring the default dtype
    # rather than the quantisation.
    if mode == "int8":
        config = BitsAndBytesConfig(load_in_8bit=True)
        return AutoModelForCausalLM.from_pretrained(
            checkpoint,
            quantization_config=config,
            dtype=torch.bfloat16,
            device_map={"": 0},
        )
    if mode == "int4":
        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            # Double quantisation also quantises the per-block scale factors, saving a
            # further ~0.4 bits/param for a negligible quality cost.
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        return AutoModelForCausalLM.from_pretrained(
            checkpoint,
            quantization_config=config,
            dtype=torch.bfloat16,
            device_map={"": 0},
        )
    raise ValueError(f"unknown mode {mode!r}")


def run(checkpoint: str, modes: list[str], batch_size: int, limit: int | None) -> dict:
    tokenizer = build_tokenizer("distilgpt2")
    prepared = build_datasets(
        load_normalised(DOLLY_REPO),
        tokenizer,
        cfg=FilterConfig(max_length=512),
        val_fraction=0.05,
        seed=42,
    )
    validation = prepared.validation
    if limit:
        validation = validation.select(range(min(limit, len(validation))))

    ckpt_tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if ckpt_tokenizer.pad_token is None:
        ckpt_tokenizer.pad_token = ckpt_tokenizer.eos_token

    results = {}
    for mode in modes:
        print(f"\n--- {mode} ---")
        model = _load(checkpoint, mode)
        model.eval()

        footprint_bytes = model.get_memory_footprint()
        metrics = evaluate_perplexity(
            model, ckpt_tokenizer, validation, batch_size=batch_size
        )
        sample = generate_for_instruction(
            model, ckpt_tokenizer, DEMO_INSTRUCTION,
            settings=GenerationSettings(max_new_tokens=60, seed=7),
        )

        results[mode] = {
            "footprint_bytes": footprint_bytes,
            "footprint_mb": footprint_bytes / 1024**2,
            "loss": metrics["loss"],
            "perplexity": metrics["perplexity"],
            "sample": sample.strip(),
        }
        print(f"  footprint {results[mode]['footprint_mb']:.1f} MB | "
              f"ppl {metrics['perplexity']:.2f}")

        del model
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "checkpoint": checkpoint,
        "n_val_examples": len(validation),
        "modes": results,
    }


def format_report(report: dict) -> str:
    modes = report["modes"]
    baseline = modes.get("bf16")

    lines = [
        "# Post-training quantisation -- size vs quality\n",
        f"Checkpoint: `{report['checkpoint']}`  ",
        f"Validation examples: {report['n_val_examples']}\n",
        "\n| Precision | Memory | vs bf16 | Val perplexity | Quality change |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode in ("bf16", "int8", "int4"):
        if mode not in modes:
            continue
        m = modes[mode]
        if baseline:
            size_delta = f"{(m['footprint_bytes'] / baseline['footprint_bytes'] - 1) * 100:+.1f}%"
            ppl_delta = (
                "--" if mode == "bf16"
                else f"{(m['perplexity'] / baseline['perplexity'] - 1) * 100:+.2f}%"
            )
        else:
            size_delta = ppl_delta = "--"
        lines.append(
            f"| {mode} | {m['footprint_mb']:.1f} MB | {size_delta} | "
            f"{m['perplexity']:.2f} | {ppl_delta} |"
        )

    lines.append(f"\n\n## Sample output at each precision\n")
    lines.append(f"Instruction: _{DEMO_INSTRUCTION}_ (seed 7, 60 new tokens)\n")
    for mode in ("bf16", "int8", "int4"):
        if mode in modes:
            lines.append(f"\n**{mode}**\n\n```\n{modes[mode]['sample']}\n```\n")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="artifacts/finetune/final")
    parser.add_argument("--run-name", default="finetune")
    parser.add_argument("--modes", nargs="+", default=["bf16", "int8", "int4"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    report = run(args.checkpoint, args.modes, args.batch_size, args.limit)

    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{args.run_name}_quantisation.md").write_text(format_report(report))
    (reports_dir / f"{args.run_name}_quantisation.json").write_text(
        json.dumps(report, indent=2)
    )
    print(f"\nwrote {reports_dir / f'{args.run_name}_quantisation.md'}")


if __name__ == "__main__":
    main()
