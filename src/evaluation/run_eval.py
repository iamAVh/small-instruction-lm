"""Evaluation entry point: quantitative metrics + qualitative generations.

    python -m src.evaluation.run_eval --checkpoint artifacts/finetune/final

Writes a markdown report and a JSON blob to ``reports/``. The markdown is what gets
quoted in the README; the JSON is there so two runs can be diffed mechanically.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ..data.build import FilterConfig, build_datasets
from ..data.load import DOLLY_REPO, load_normalised
from ..generate import GenerationSettings, generate_for_instruction, load_for_inference
from ..model.build import build_tokenizer
from .metrics import evaluate_perplexity
from .prompts import EVAL_PROMPTS, distinct_token_ratio, is_degenerate, repeated_ngram_ratio

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def build_report(
    run_name: str,
    checkpoint: str,
    val_metrics: dict,
    generations: list[dict],
    settings: GenerationSettings,
) -> str:
    lines: list[str] = []
    lines.append(f"# Evaluation report -- `{run_name}`\n")
    lines.append(f"Checkpoint: `{checkpoint}`\n")

    lines.append("\n## Quantitative\n")
    lines.append(f"- Validation loss: **{val_metrics['loss']:.4f}**")
    lines.append(f"- Validation perplexity: **{val_metrics['perplexity']:.2f}**")
    lines.append(f"- Validation examples: {val_metrics['n_examples']:,}")
    lines.append(f"- Supervised (response) tokens scored: {val_metrics['n_supervised_tokens']:,}\n")

    if "per_category" in val_metrics:
        lines.append("\n### Perplexity by task category\n")
        lines.append("| Category | Loss | Perplexity | Response tokens |")
        lines.append("|---|---:|---:|---:|")
        for cat, m in sorted(
            val_metrics["per_category"].items(), key=lambda kv: kv[1]["perplexity"]
        ):
            lines.append(
                f"| {cat} | {m['loss']:.4f} | {m['perplexity']:.2f} | {m['n_tokens']:,} |"
            )
        lines.append("")

    lines.append("\n## Qualitative -- held-out prompts\n")
    lines.append(
        f"Decoding: `temperature={settings.temperature}`, `top_k={settings.top_k}`, "
        f"`top_p={settings.top_p}`, `max_new_tokens={settings.max_new_tokens}`, "
        f"`repetition_penalty={settings.repetition_penalty}`, `seed={settings.seed}`.\n"
    )
    for g in generations:
        lines.append(f"\n### {g['category']}\n")
        lines.append(f"**Instruction:** {g['instruction']}\n")
        if g["context"]:
            lines.append(f"**Input:** {g['context']}\n")
        lines.append(f"**Output:**\n\n```\n{g['output'].strip()}\n```\n")
        lines.append(
            f"_repeated 4-gram ratio: {g['repeated_ngram_ratio']:.2f}; "
            f"distinct-token ratio: {g['distinct_token_ratio']:.2f}; "
            f"flagged degenerate: {g['degenerate']}_\n"
        )

    n_bad = sum(1 for g in generations if g["degenerate"])
    lines.append(
        f"\n**Quality gate:** {len(generations) - n_bad}/{len(generations)} prompts "
        f"produced non-degenerate output.\n"
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--dataset-name", default=DOLLY_REPO)
    parser.add_argument("--base-model", default="distilgpt2",
                        help="tokeniser source used to rebuild the validation split")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--gen-seed", type=int, default=1234)
    args = parser.parse_args()

    run_name = args.run_name or Path(args.checkpoint).parent.name
    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading checkpoint {args.checkpoint} ...")
    model, tokenizer = load_for_inference(args.checkpoint)

    # The split is rebuilt with the same seed and filter settings used in training, so
    # "validation" here is the same set of rows the model never saw.
    print("rebuilding validation split ...")
    split_tokenizer = build_tokenizer(args.base_model)
    prepared = build_datasets(
        load_normalised(args.dataset_name),
        split_tokenizer,
        cfg=FilterConfig(max_length=args.max_length),
        val_fraction=args.val_fraction,
        seed=args.seed,
    )

    print("computing perplexity ...")
    val_metrics = evaluate_perplexity(
        model, tokenizer, prepared.validation, batch_size=args.batch_size
    )
    print(f"  val loss {val_metrics['loss']:.4f} | ppl {val_metrics['perplexity']:.2f}")

    print("generating held-out completions ...")
    settings = GenerationSettings(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        seed=args.gen_seed,
    )
    generations = []
    for category, instruction, context in EVAL_PROMPTS:
        output = generate_for_instruction(
            model, tokenizer, instruction, context, settings
        )
        generations.append(
            {
                "category": category,
                "instruction": instruction,
                "context": context,
                "output": output,
                "repeated_ngram_ratio": repeated_ngram_ratio(output),
                "distinct_token_ratio": distinct_token_ratio(output),
                "degenerate": is_degenerate(output),
            }
        )
        flag = "DEGENERATE" if generations[-1]["degenerate"] else "ok"
        print(f"  [{flag:>10}] {category}: {output.strip()[:80]!r}")

    report = build_report(run_name, args.checkpoint, val_metrics, generations, settings)
    (reports_dir / f"{run_name}_eval.md").write_text(report)
    (reports_dir / f"{run_name}_eval.json").write_text(
        json.dumps(
            {"checkpoint": args.checkpoint, "validation": val_metrics,
             "generations": generations},
            indent=2,
        )
    )
    print(f"\nwrote {reports_dir / f'{run_name}_eval.md'}")


if __name__ == "__main__":
    main()
