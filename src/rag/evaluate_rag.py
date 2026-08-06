"""Does retrieval actually help? A three-way controlled comparison.

The per-category evaluation found a 3-5x perplexity gap between tasks whose answer
sits in a provided passage (closed_qa ~7) and tasks needing recall from parameters
(open_qa ~21). If that reading is right, then *supplying* a passage should move an
answer from the expensive regime to the cheap one -- which is exactly what RAG does.

This script tests that directly. It takes validation examples that have a gold context,
strips it away, and measures the perplexity of the gold response under three conditions:

    no_context   the question alone -- the model must recall from parameters
    retrieved    BM25 retrieves a passage from the corpus and prepends it
    oracle       the true gold passage is prepended (the upper bound retrieval aims at)

``oracle`` matters: without it, a gain from ``retrieved`` cannot be separated from the
model simply liking longer prompts, and the headroom left for a better retriever is
invisible.

**On the corpus:** it is built from context passages across the whole dataset,
including validation. That is deliberate and is what a knowledge base *is* -- retrieval
can only succeed if the answer is somewhere in the corpus. It is not training leakage;
no model weights ever see it. But it does mean these numbers describe retrieval quality
given a corpus that contains the answer, which is the optimistic case.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from datasets import Dataset

from ..data.format import build_prompt
from ..data.load import DOLLY_REPO, load_normalised
from ..data.build import FilterConfig, build_datasets
from ..generate import load_for_inference
from ..model.build import build_tokenizer
from .retriever import BM25Retriever, build_context

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MIN_PASSAGE_CHARS = 200


@torch.no_grad()
def score_response(model, tokenizer, prompt: str, response: str, max_length: int = 1024):
    """Summed cross-entropy of ``response`` given ``prompt``, and its token count.

    Only response tokens are scored -- the prompt is masked -- so conditions with very
    different prompt lengths stay directly comparable. Returning the sum and the count
    (rather than a mean) lets the caller aggregate token-weighted across examples.
    """
    device = next(model.parameters()).device
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    response_ids = tokenizer(
        response + (tokenizer.eos_token or ""), add_special_tokens=False
    )["input_ids"]

    # Trim the prompt from the left if the pair overflows, so the response -- the part
    # being scored -- always survives intact.
    overflow = len(prompt_ids) + len(response_ids) - max_length
    if overflow > 0:
        prompt_ids = prompt_ids[overflow:]
    if not prompt_ids or not response_ids:
        return 0.0, 0

    input_ids = torch.tensor([prompt_ids + response_ids], device=device)
    labels = torch.tensor(
        [[-100] * len(prompt_ids) + response_ids], device=device
    )

    logits = model(input_ids=input_ids).logits
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1, :].reshape(-1, logits.size(-1)).float(),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    n_tokens = int((labels[:, 1:] != -100).sum())
    return float(loss), n_tokens


def build_corpus(dataset: Dataset) -> list[str]:
    """Unique, reasonably-sized context passages -- the knowledge base."""
    seen: set[str] = set()
    corpus: list[str] = []
    for context in dataset["context"]:
        text = (context or "").strip()
        if len(text) < MIN_PASSAGE_CHARS or text in seen:
            continue
        seen.add(text)
        corpus.append(text)
    return corpus


def evaluate(checkpoint: str, top_k: int, limit: int, seed: int, max_length: int) -> dict:
    model, tokenizer = load_for_inference(checkpoint)
    split_tokenizer = build_tokenizer("distilgpt2")

    raw = load_normalised(DOLLY_REPO)
    prepared = build_datasets(
        raw, split_tokenizer, cfg=FilterConfig(max_length=512), val_fraction=0.05, seed=seed
    )

    corpus = build_corpus(raw)
    retriever = BM25Retriever(corpus)
    corpus_index = {text: i for i, text in enumerate(corpus)}
    print(f"corpus: {len(corpus):,} passages")

    # Only examples that *have* a gold passage can be evaluated this way -- for the
    # rest there is no ground truth about what retrieval should have found.
    candidates = [
        row for row in prepared.val_raw
        if len((row["context"] or "").strip()) >= MIN_PASSAGE_CHARS
    ][:limit]
    print(f"evaluating {len(candidates)} validation examples with a gold passage")

    totals = {c: [0.0, 0] for c in ("no_context", "retrieved", "oracle")}
    hits_at_k = 0
    hits_at_1 = 0
    per_example = []

    for row in candidates:
        instruction, gold_context, response = (
            row["instruction"], row["context"].strip(), row["response"]
        )

        results = retriever.search(instruction, top_k=top_k)
        retrieved_context = build_context(results)

        gold_index = corpus_index.get(gold_context)
        ranked = [r.index for r in results]
        if gold_index is not None:
            hits_at_k += gold_index in ranked
            hits_at_1 += bool(ranked) and ranked[0] == gold_index

        prompts = {
            "no_context": build_prompt(instruction, ""),
            "retrieved": build_prompt(instruction, retrieved_context),
            "oracle": build_prompt(instruction, gold_context),
        }
        example = {"instruction": instruction, "category": row["category"]}
        for condition, prompt in prompts.items():
            loss_sum, n_tokens = score_response(
                model, tokenizer, prompt, response, max_length
            )
            totals[condition][0] += loss_sum
            totals[condition][1] += n_tokens
            example[condition] = loss_sum / n_tokens if n_tokens else None
        per_example.append(example)

    summary = {}
    for condition, (loss_sum, n_tokens) in totals.items():
        mean = loss_sum / max(n_tokens, 1)
        summary[condition] = {
            "loss": mean,
            "perplexity": math.exp(min(mean, 20)),
            "n_tokens": n_tokens,
        }

    n = max(len(candidates), 1)
    return {
        "checkpoint": checkpoint,
        "corpus_passages": len(corpus),
        "n_examples": len(candidates),
        "top_k": top_k,
        "retrieval": {
            f"recall_at_{top_k}": hits_at_k / n,
            "recall_at_1": hits_at_1 / n,
        },
        "conditions": summary,
        "per_example": per_example,
    }


def format_report(report: dict) -> str:
    conditions = report["conditions"]
    baseline_ppl = conditions["no_context"]["perplexity"]
    top_k = report["top_k"]
    recall_at_k = report["retrieval"][f"recall_at_{top_k}"]

    lines = [
        "# RAG evaluation\n",
        f"Checkpoint: `{report['checkpoint']}`  ",
        f"Corpus: {report['corpus_passages']:,} passages · "
        f"{report['n_examples']} validation examples · top-k = {top_k}\n",
        "\n## Retrieval quality\n",
        f"- Recall@{top_k}: **{recall_at_k:.1%}**",
        f"- Recall@1: **{report['retrieval']['recall_at_1']:.1%}**\n",
        "\n## Response perplexity by condition\n",
        "| Condition | Loss | Perplexity | vs no-context |",
        "|---|---:|---:|---:|",
    ]
    for name, label in [
        ("no_context", "No context (recall from parameters)"),
        ("retrieved", "BM25-retrieved context"),
        ("oracle", "Gold context (oracle upper bound)"),
    ]:
        metrics = conditions[name]
        if name == "no_context":
            delta = "--"
        else:
            delta = f"{(metrics['perplexity'] / baseline_ppl - 1) * 100:+.1f}%"
        lines.append(
            f"| {label} | {metrics['loss']:.4f} | {metrics['perplexity']:.2f} | {delta} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="artifacts/finetune/final")
    parser.add_argument("--run-name", default="finetune")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args()

    report = evaluate(
        args.checkpoint, args.top_k, args.limit, args.seed, args.max_length
    )

    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{args.run_name}_rag_eval.md").write_text(format_report(report))
    (reports_dir / f"{args.run_name}_rag_eval.json").write_text(json.dumps(report, indent=2))

    c = report["conditions"]
    print(f"\nrecall@{args.top_k}: {report['retrieval'][f'recall_at_{args.top_k}']:.1%} | "
          f"recall@1: {report['retrieval']['recall_at_1']:.1%}")
    for name in ("no_context", "retrieved", "oracle"):
        print(f"  {name:12s} loss {c[name]['loss']:.4f}  ppl {c[name]['perplexity']:7.2f}")


if __name__ == "__main__":
    main()
