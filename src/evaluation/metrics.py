"""Quantitative evaluation: loss, perplexity, and a per-category breakdown.

Perplexity is token-weighted, not batch-weighted: the cross-entropy is summed over
every supervised token and divided by the token count at the very end. Averaging the
per-batch means instead would silently over-weight short examples, and with dynamic
padding the batches here vary a lot in length.

Because prompt tokens carry ``-100`` labels, all of these numbers describe how well
the model predicts *responses* -- which is the thing the model is actually for.
"""

from __future__ import annotations

import math

import torch
from datasets import Dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ..data.build import DataCollatorForCausalLM


@torch.no_grad()
def evaluate_perplexity(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    dataset: Dataset,
    batch_size: int = 16,
    device: torch.device | str | None = None,
) -> dict:
    """Return overall and per-category loss/perplexity over a tokenised split."""
    device = device or next(model.parameters()).device
    model.eval()
    collator = DataCollatorForCausalLM(tokenizer)

    categories = dataset["category"] if "category" in dataset.column_names else None
    total_loss = 0.0
    total_tokens = 0
    per_category: dict[str, list[float]] = {}

    for start in range(0, len(dataset), batch_size):
        rows = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        batch = collator(rows)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

        # Causal shift, then per-token CE with no reduction so tokens can be
        # attributed back to the example (and category) they came from.
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        losses = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)).float(),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).view(shift_labels.shape)

        valid = (shift_labels != -100).float()
        per_example_loss = (losses * valid).sum(dim=1)
        per_example_tokens = valid.sum(dim=1)

        total_loss += per_example_loss.sum().item()
        total_tokens += per_example_tokens.sum().item()

        if categories is not None:
            for i in range(len(rows)):
                n = per_example_tokens[i].item()
                if n == 0:
                    continue
                cat = categories[start + i]
                per_category.setdefault(cat, [0.0, 0.0])
                per_category[cat][0] += per_example_loss[i].item()
                per_category[cat][1] += n

    mean_loss = total_loss / max(total_tokens, 1)
    result = {
        "loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 20)),
        "n_examples": len(dataset),
        "n_supervised_tokens": int(total_tokens),
    }
    if per_category:
        result["per_category"] = {
            cat: {
                "loss": loss_sum / max(tok, 1),
                "perplexity": math.exp(min(loss_sum / max(tok, 1), 20)),
                "n_tokens": int(tok),
            }
            for cat, (loss_sum, tok) in sorted(per_category.items())
        }
    return result
