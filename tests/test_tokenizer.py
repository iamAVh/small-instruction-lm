"""Scenario 1 -- tokenizer round-trip.

encode(text) -> decode(...) must reproduce the original string. GPT-2 uses byte-level
BPE, so this is expected to be lossless for *any* input including emoji and control
characters -- there is no <unk> token to silently swallow bytes. A failure here would
mean the pipeline is corrupting data before the model ever sees it.
"""

from __future__ import annotations

import pytest

from src.data.format import build_prompt, build_text


def test_round_trip_reproduces_original_exactly(tokenizer, sample_texts):
    for text in sample_texts:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        assert decoded == text, f"round-trip changed the string: {text!r} -> {decoded!r}"


def test_round_trip_on_real_dataset_rows(tokenizer, raw_dataset):
    """The round-trip must hold on the actual training text, not just toy strings."""
    for row in raw_dataset.select(range(50)):
        text = build_text(row["instruction"], row["context"], row["response"])
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        assert tokenizer.decode(ids, skip_special_tokens=False) == text


def test_round_trip_preserves_the_prompt_template(tokenizer):
    """The template's markers must survive tokenisation intact.

    Inference splits the model's output on the response header, so if BPE mangled
    those marker strings the prompt/completion boundary would move at generation time.
    """
    prompt = build_prompt("What is 2 + 2?", "Some context here.")
    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    assert decoded == prompt
    assert "### Instruction:" in decoded
    assert "### Input:" in decoded
    assert "### Response:" in decoded


def test_empty_string_round_trips_to_empty(tokenizer):
    ids = tokenizer("", add_special_tokens=False)["input_ids"]
    assert tokenizer.decode(ids, skip_special_tokens=False) == ""


def test_pad_token_is_configured(tokenizer):
    """The collator relies on a pad id existing; assert it rather than assume it."""
    assert tokenizer.pad_token is not None
    assert tokenizer.pad_token_id is not None


@pytest.mark.parametrize("text", ["hello world", "### Response:\n", "🚀🚀🚀"])
def test_round_trip_is_idempotent(tokenizer, text):
    """Encoding twice must give the same ids -- no hidden state in the tokeniser."""
    first = tokenizer(text, add_special_tokens=False)["input_ids"]
    second = tokenizer(text, add_special_tokens=False)["input_ids"]
    assert first == second
