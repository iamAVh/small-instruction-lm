"""Dataset loading and schema normalisation.

Only Dolly-15k is wired up (the assignment says pick exactly one dataset), but the
normalisation step is kept separate from the loading step so swapping in Alpaca or
UltraChat would mean writing one new ``_normalise_*`` function rather than touching
the rest of the pipeline.
"""

from __future__ import annotations

from datasets import Dataset, load_dataset

DOLLY_REPO = "databricks/databricks-dolly-15k"

#: Columns every normalised dataset exposes downstream. ``category`` is carried
#: through so evaluation can break perplexity down by task type.
NORMALISED_COLUMNS = ["instruction", "context", "response", "category"]


def load_raw(dataset_name: str = DOLLY_REPO, split: str = "train") -> Dataset:
    """Load the untouched dataset straight from the Hugging Face hub."""
    return load_dataset(dataset_name, split=split)


def normalise(dataset: Dataset) -> Dataset:
    """Coerce a raw dataset into the four canonical columns.

    Dolly already uses these names, so this is mostly a guard: it fails loudly if the
    upstream schema ever changes, and strips whitespace once here so that every
    downstream stage (dedupe, filtering, templating) sees the same canonical strings.
    """
    missing = set(NORMALISED_COLUMNS) - set(dataset.column_names)
    if missing:
        raise ValueError(
            f"dataset is missing expected columns {sorted(missing)}; "
            f"got {dataset.column_names}"
        )

    def _strip(example: dict) -> dict:
        return {
            "instruction": (example["instruction"] or "").strip(),
            "context": (example["context"] or "").strip(),
            "response": (example["response"] or "").strip(),
            "category": (example["category"] or "unknown").strip(),
        }

    extra = [c for c in dataset.column_names if c not in NORMALISED_COLUMNS]
    return dataset.map(_strip, remove_columns=extra, desc="normalising schema")


def load_normalised(dataset_name: str = DOLLY_REPO, split: str = "train") -> Dataset:
    """Convenience wrapper: load then normalise."""
    return normalise(load_raw(dataset_name, split))
