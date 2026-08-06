"""Dedupe -> filter -> split -> tokenise, plus the causal-LM collator.

Ordering matters and is deliberate:

1. **Dedupe before splitting.** Dolly contains rows with byte-identical
   instruction+context. If we split first, the same question can land in both train
   and validation, and the "no leakage" check passes trivially while validation loss
   is quietly optimistic. Deduping first makes the leakage guarantee real.
2. **Filter before splitting**, so the reported train/val sizes describe rows that
   actually get trained on.
3. **Split before tokenising**, so the split is defined over examples rather than
   over padded tensors, and so tokeniser changes can never move the boundary.

Every stage records how many rows it dropped; ``PipelineStats`` is what the README's
filtering table is generated from, rather than numbers typed in by hand.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, asdict
from typing import Any

import torch
from datasets import Dataset, DatasetDict
from transformers import PreTrainedTokenizerBase

from .format import build_completion, build_prompt

LABEL_IGNORE_INDEX = -100


@dataclass
class FilterConfig:
    """Filtering knobs. Defaults are the ones documented in the README."""

    min_response_chars: int = 1
    min_instruction_chars: int = 1
    max_length: int = 512
    drop_duplicates: bool = True


@dataclass
class PipelineStats:
    """Row counts at each stage, for honest reporting."""

    raw_rows: int = 0
    dropped_empty_instruction: int = 0
    dropped_empty_response: int = 0
    dropped_duplicates: int = 0
    dropped_prompt_too_long: int = 0
    truncated_completions: int = 0
    train_rows: int = 0
    val_rows: int = 0
    category_counts: dict[str, int] = field(default_factory=dict)

    @property
    def kept_rows(self) -> int:
        return self.train_rows + self.val_rows

    def as_dict(self) -> dict[str, Any]:
        return asdict(self) | {"kept_rows": self.kept_rows}


def example_fingerprint(instruction: str, context: str) -> str:
    """Stable hash of the *input* half of an example.

    Case- and whitespace-insensitive so that trivially-reworded duplicates collapse
    together. The response is deliberately excluded: two rows asking the identical
    question with different answers are still leakage if they straddle the split.
    """
    key = f"{(instruction or '').strip().lower()}\x00{(context or '').strip().lower()}"
    key = " ".join(key.split())
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def dedupe(dataset: Dataset, stats: PipelineStats) -> Dataset:
    """Drop rows whose instruction+context fingerprint was already seen."""
    seen: set[str] = set()
    keep: list[bool] = []
    for instruction, context in zip(dataset["instruction"], dataset["context"]):
        fp = example_fingerprint(instruction, context)
        is_new = fp not in seen
        seen.add(fp)
        keep.append(is_new)
    stats.dropped_duplicates = len(keep) - sum(keep)
    return dataset.select([i for i, k in enumerate(keep) if k])


def apply_filters(dataset: Dataset, cfg: FilterConfig, stats: PipelineStats) -> Dataset:
    """Drop empty/degenerate rows, recording why each was dropped."""
    keep: list[int] = []
    for i, (instruction, response) in enumerate(
        zip(dataset["instruction"], dataset["response"])
    ):
        if len((instruction or "").strip()) < cfg.min_instruction_chars:
            stats.dropped_empty_instruction += 1
            continue
        if len((response or "").strip()) < cfg.min_response_chars:
            stats.dropped_empty_response += 1
            continue
        keep.append(i)
    return dataset.select(keep)


def split_train_val(
    dataset: Dataset, val_fraction: float, seed: int
) -> tuple[Dataset, Dataset]:
    """Shuffle with a fixed seed, then cut. Deterministic for a given seed."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    if len(dataset) < 2:
        raise ValueError(
            f"need at least 2 examples to form a train/val split, got {len(dataset)}"
        )
    shuffled = dataset.shuffle(seed=seed)
    # Clamped on both sides: at least one validation row, and never so many that the
    # training split comes back empty (which small or heavily-filtered inputs can hit).
    n_val = min(max(1, int(len(shuffled) * val_fraction)), len(shuffled) - 1)
    val = shuffled.select(range(n_val))
    train = shuffled.select(range(n_val, len(shuffled)))
    return train, val


def tokenise_split(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    cfg: FilterConfig,
    stats: PipelineStats,
    mask_prompt: bool = True,
) -> Dataset:
    """Tokenise into ``input_ids``/``attention_mask``/``labels``.

    Prompt tokens are set to ``-100`` in ``labels`` when ``mask_prompt`` is on, so the
    loss is computed only over the response. Training on the prompt too is the more
    common quick-and-dirty choice, but it spends capacity teaching a 82M-parameter
    model to reproduce question text it will always be *given* at inference.

    Truncation drops tokens from the right of the completion. Rows whose prompt alone
    fills the context window are dropped outright -- after truncation they would carry
    zero supervised tokens and contribute a NaN loss.
    """
    eos = tokenizer.eos_token or ""
    kept: dict[str, list] = {"input_ids": [], "attention_mask": [], "labels": [], "category": []}

    for instruction, context, response, category in zip(
        dataset["instruction"],
        dataset["context"],
        dataset["response"],
        dataset["category"],
    ):
        prompt = build_prompt(instruction, context)
        completion = build_completion(response) + eos

        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]

        if len(prompt_ids) >= cfg.max_length:
            stats.dropped_prompt_too_long += 1
            continue

        input_ids = prompt_ids + completion_ids
        if len(input_ids) > cfg.max_length:
            stats.truncated_completions += 1
            input_ids = input_ids[: cfg.max_length]

        if mask_prompt:
            labels = [LABEL_IGNORE_INDEX] * len(prompt_ids) + completion_ids
            labels = labels[: len(input_ids)]
        else:
            labels = list(input_ids)

        kept["input_ids"].append(input_ids)
        kept["attention_mask"].append([1] * len(input_ids))
        kept["labels"].append(labels)
        kept["category"].append(category)

    return Dataset.from_dict(kept)


class DataCollatorForCausalLM:
    """Pad a batch to its own longest sequence (not to ``max_length``).

    ``padding="max_length"`` would pad every one of the ~13k rows out to 512 tokens;
    Dolly's median example is far shorter, so that wastes the majority of every batch
    on padding. Padding per-batch instead is a straight throughput win for identical
    results.

    Label padding uses ``-100`` rather than the pad token id. That distinction matters
    here because ``pad_token`` is aliased to ``eos_token`` for GPT-2 -- padding labels
    with the raw id would mask out the genuine end-of-sequence token the model needs
    to learn, and it would never stop generating.
    """

    def __init__(self, tokenizer: PreTrainedTokenizerBase, pad_to_multiple_of: int | None = 8):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of
        if tokenizer.pad_token_id is None:
            raise ValueError("tokenizer needs a pad_token_id set before collating")

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of:
            m = self.pad_to_multiple_of
            max_len = ((max_len + m - 1) // m) * m

        pad_id = self.tokenizer.pad_token_id
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for f in features:
            n_pad = max_len - len(f["input_ids"])
            batch["input_ids"].append(list(f["input_ids"]) + [pad_id] * n_pad)
            batch["attention_mask"].append(list(f["attention_mask"]) + [0] * n_pad)
            batch["labels"].append(
                list(f["labels"]) + [LABEL_IGNORE_INDEX] * n_pad
            )
        return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}


@dataclass
class PreparedData:
    """Everything the training and evaluation scripts need from the pipeline.

    The untokenised splits ride along next to the tensors so evaluation can render
    real prompts, and so the leakage test can compare fingerprints on text rather
    than on token ids.
    """

    tokenised: DatasetDict
    stats: PipelineStats
    train_raw: Dataset
    val_raw: Dataset

    @property
    def train(self) -> Dataset:
        return self.tokenised["train"]

    @property
    def validation(self) -> Dataset:
        return self.tokenised["validation"]


def build_datasets(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    cfg: FilterConfig | None = None,
    val_fraction: float = 0.05,
    seed: int = 42,
    mask_prompt: bool = True,
) -> PreparedData:
    """Run the full pipeline: filter -> dedupe -> split -> tokenise."""
    cfg = cfg or FilterConfig()
    stats = PipelineStats(raw_rows=len(dataset))

    dataset = apply_filters(dataset, cfg, stats)
    if cfg.drop_duplicates:
        dataset = dedupe(dataset, stats)

    counts: dict[str, int] = {}
    for category in dataset["category"]:
        counts[category] = counts.get(category, 0) + 1
    stats.category_counts = dict(sorted(counts.items()))

    train_raw, val_raw = split_train_val(dataset, val_fraction, seed)

    train = tokenise_split(train_raw, tokenizer, cfg, stats, mask_prompt)
    val = tokenise_split(val_raw, tokenizer, cfg, stats, mask_prompt)

    stats.train_rows = len(train)
    stats.val_rows = len(val)

    return PreparedData(
        tokenised=DatasetDict({"train": train, "validation": val}),
        stats=stats,
        train_raw=train_raw,
        val_raw=val_raw,
    )
