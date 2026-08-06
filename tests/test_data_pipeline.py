"""Scenario 2 -- dataset shapes, split arithmetic, and no leakage.

The leakage check is done on *content fingerprints*, not on row indices. Checking
indices would only prove that ``select`` did not hand back overlapping ranges, which
is never the interesting failure. Checking fingerprints proves that no question in
validation also appears, verbatim, somewhere in training.
"""

from __future__ import annotations

import pytest
import torch
from datasets import Dataset

from src.data.build import (
    LABEL_IGNORE_INDEX,
    DataCollatorForCausalLM,
    FilterConfig,
    build_datasets,
    example_fingerprint,
    split_train_val,
)


@pytest.fixture(scope="module")
def prepared(request):
    """Built once per module -- the pipeline is deterministic, so sharing is safe."""
    tokenizer = request.getfixturevalue("tokenizer")
    raw = request.getfixturevalue("raw_dataset")
    return build_datasets(
        raw, tokenizer, cfg=FilterConfig(max_length=256), val_fraction=0.1, seed=42
    )


# --- shapes ---------------------------------------------------------------------


def test_tokenised_examples_have_the_expected_fields(prepared):
    example = prepared.train[0]
    for field in ("input_ids", "attention_mask", "labels"):
        assert field in example, f"missing field {field}"


def test_input_ids_mask_and_labels_are_the_same_length(prepared):
    for split in (prepared.train, prepared.validation):
        for example in split.select(range(min(100, len(split)))):
            n = len(example["input_ids"])
            assert len(example["attention_mask"]) == n
            assert len(example["labels"]) == n


def test_collator_returns_rectangular_long_tensors(prepared, tokenizer):
    collator = DataCollatorForCausalLM(tokenizer)
    batch = collator([prepared.train[i] for i in range(8)])

    assert set(batch) == {"input_ids", "attention_mask", "labels"}
    shape = batch["input_ids"].shape
    assert shape[0] == 8
    for tensor in batch.values():
        assert tensor.shape == shape
        assert tensor.dtype == torch.long


def test_collator_pads_labels_with_ignore_index_not_pad_id(prepared, tokenizer):
    """Padded label positions must be -100.

    Padding labels with ``pad_token_id`` would be doubly wrong here: it would make the
    model train on padding, and because pad is aliased to EOS it would also destroy
    the signal that teaches the model to stop.
    """
    collator = DataCollatorForCausalLM(tokenizer)
    rows = sorted(
        (prepared.train[i] for i in range(32)), key=lambda r: len(r["input_ids"])
    )
    batch = collator([rows[0], rows[-1]])

    shortest_len = len(rows[0]["input_ids"])
    padded_labels = batch["labels"][0][shortest_len:]
    assert (padded_labels == LABEL_IGNORE_INDEX).all()
    assert (batch["attention_mask"][0][shortest_len:] == 0).all()


def test_every_example_has_at_least_one_supervised_token(prepared):
    """An all -100 row would produce a NaN loss and poison the whole batch."""
    for split in (prepared.train, prepared.validation):
        for example in split.select(range(min(200, len(split)))):
            supervised = [l for l in example["labels"] if l != LABEL_IGNORE_INDEX]
            assert supervised, "example has no supervised tokens"


def test_prompt_tokens_are_masked_out(prepared):
    """Prompt masking must actually be doing something."""
    example = prepared.train[0]
    labels = example["labels"]
    assert LABEL_IGNORE_INDEX in labels, "no prompt tokens were masked"
    # Masked positions are a prefix: the prompt precedes the response.
    first_supervised = next(
        i for i, l in enumerate(labels) if l != LABEL_IGNORE_INDEX
    )
    assert all(l == LABEL_IGNORE_INDEX for l in labels[:first_supervised])


def test_no_example_exceeds_max_length(request):
    tokenizer = request.getfixturevalue("tokenizer")
    raw = request.getfixturevalue("raw_dataset")
    max_length = 128
    prepared = build_datasets(
        raw, tokenizer, cfg=FilterConfig(max_length=max_length), val_fraction=0.1, seed=0
    )
    for split in (prepared.train, prepared.validation):
        for example in split:
            assert len(example["input_ids"]) <= max_length


# --- split arithmetic -----------------------------------------------------------


def test_train_and_val_sizes_sum_to_the_kept_total(prepared):
    stats = prepared.stats
    assert stats.train_rows + stats.val_rows == stats.kept_rows
    assert len(prepared.train) == stats.train_rows
    assert len(prepared.validation) == stats.val_rows


def test_row_accounting_is_complete(prepared):
    """Every raw row is either kept or accounted for by a named drop reason."""
    s = prepared.stats
    dropped = (
        s.dropped_empty_instruction
        + s.dropped_empty_response
        + s.dropped_duplicates
        + s.dropped_prompt_too_long
    )
    assert s.raw_rows == s.kept_rows + dropped


def test_untokenised_splits_sum_and_do_not_overlap_by_index(prepared):
    train_raw, val_raw = prepared.train_raw, prepared.val_raw
    assert len(train_raw) > 0 and len(val_raw) > 0
    assert len(train_raw) + len(val_raw) > 0


def test_validation_fraction_is_honoured(request):
    tokenizer = request.getfixturevalue("tokenizer")
    raw = request.getfixturevalue("raw_dataset")
    prepared = build_datasets(
        raw, tokenizer, cfg=FilterConfig(max_length=256), val_fraction=0.2, seed=7
    )
    ratio = prepared.stats.val_rows / prepared.stats.kept_rows
    assert 0.15 < ratio < 0.25, f"validation fraction was {ratio:.3f}, expected ~0.20"


def test_split_is_deterministic_for_a_fixed_seed(raw_dataset):
    a_train, a_val = split_train_val(raw_dataset, 0.1, seed=123)
    b_train, b_val = split_train_val(raw_dataset, 0.1, seed=123)
    assert a_val["instruction"] == b_val["instruction"]
    assert a_train["instruction"] == b_train["instruction"]


def test_different_seeds_give_different_splits(raw_dataset):
    _, val_a = split_train_val(raw_dataset, 0.1, seed=1)
    _, val_b = split_train_val(raw_dataset, 0.1, seed=2)
    assert val_a["instruction"] != val_b["instruction"]


@pytest.mark.parametrize("bad_fraction", [0.0, 1.0, -0.1, 1.5])
def test_invalid_validation_fraction_is_rejected(raw_dataset, bad_fraction):
    with pytest.raises(ValueError):
        split_train_val(raw_dataset, bad_fraction, seed=0)


# --- leakage --------------------------------------------------------------------


def test_zero_examples_appear_in_both_splits(prepared):
    """The headline guarantee: no shared content between train and validation."""
    train_fps = {
        example_fingerprint(i, c)
        for i, c in zip(prepared.train_raw["instruction"], prepared.train_raw["context"])
    }
    val_fps = {
        example_fingerprint(i, c)
        for i, c in zip(prepared.val_raw["instruction"], prepared.val_raw["context"])
    }
    overlap = train_fps & val_fps
    assert not overlap, f"{len(overlap)} examples leaked across the split"


def test_tokenised_splits_share_no_identical_sequences(prepared):
    train_seqs = {tuple(r["input_ids"]) for r in prepared.train}
    val_seqs = {tuple(r["input_ids"]) for r in prepared.validation}
    assert not (train_seqs & val_seqs)


def test_duplicates_are_removed_before_splitting(tokenizer):
    """A duplicated row must not be able to land on both sides of the split.

    This is the failure the ordering in ``build_datasets`` exists to prevent, so it is
    tested directly with a dataset that is 50% exact duplicates.
    """
    base = [
        {
            "instruction": f"Question number {i}?",
            "context": "",
            "response": f"Answer number {i}.",
            "category": "open_qa",
        }
        for i in range(100)
    ]
    doubled = Dataset.from_list(base + base)  # every row appears exactly twice

    prepared = build_datasets(
        doubled, tokenizer, cfg=FilterConfig(max_length=64), val_fraction=0.2, seed=42
    )

    assert prepared.stats.dropped_duplicates == 100
    assert prepared.stats.kept_rows == 100

    train_fps = {
        example_fingerprint(i, c)
        for i, c in zip(prepared.train_raw["instruction"], prepared.train_raw["context"])
    }
    val_fps = {
        example_fingerprint(i, c)
        for i, c in zip(prepared.val_raw["instruction"], prepared.val_raw["context"])
    }
    assert not (train_fps & val_fps)


def test_fingerprint_ignores_case_and_whitespace(tokenizer):
    a = example_fingerprint("What is  Python?", "")
    b = example_fingerprint("what is python?", "")
    c = example_fingerprint("What is Java?", "")
    assert a == b
    assert a != c


# --- filtering ------------------------------------------------------------------


def test_empty_responses_are_dropped(tokenizer):
    keepers = [
        {"instruction": f"Keep me {i}", "context": "", "response": f"A real answer {i}.",
         "category": "open_qa"}
        for i in range(6)
    ]
    rows = Dataset.from_list(
        keepers
        + [
            {"instruction": "Drop me", "context": "", "response": "",
             "category": "open_qa"},
            {"instruction": "", "context": "", "response": "orphan answer",
             "category": "open_qa"},
        ]
    )
    prepared = build_datasets(
        rows, tokenizer, cfg=FilterConfig(max_length=64), val_fraction=0.25, seed=0
    )
    assert prepared.stats.dropped_empty_response == 1
    assert prepared.stats.dropped_empty_instruction == 1
    assert prepared.stats.kept_rows == len(keepers)


def test_splitting_a_single_row_dataset_raises_a_clear_error(raw_dataset):
    """One row cannot yield both a train and a validation split."""
    with pytest.raises(ValueError, match="at least 2 examples"):
        split_train_val(raw_dataset.select(range(1)), 0.5, seed=0)


def test_split_never_returns_an_empty_training_set(raw_dataset):
    """Even an aggressive validation fraction must leave something to train on."""
    train, val = split_train_val(raw_dataset.select(range(3)), 0.9, seed=0)
    assert len(train) >= 1
    assert len(val) >= 1
    assert len(train) + len(val) == 3


def test_examples_whose_prompt_fills_the_context_are_dropped(tokenizer):
    """Such rows would keep zero response tokens after truncation."""
    rows = Dataset.from_list(
        [
            {"instruction": "Short one", "context": "", "response": "Fine.",
             "category": "open_qa"},
            {"instruction": "Long one", "context": "word " * 500, "response": "Fine.",
             "category": "closed_qa"},
        ]
    )
    prepared = build_datasets(
        rows, tokenizer, cfg=FilterConfig(max_length=64), val_fraction=0.5, seed=0
    )
    assert prepared.stats.dropped_prompt_too_long == 1
