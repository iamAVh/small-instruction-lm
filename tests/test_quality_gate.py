"""Scenario 10 -- a lightweight quality gate over a fixed prompt set.

Eight domain-appropriate prompts (one per Dolly category) must each produce non-empty
output with no obvious repetition loop, under a sensible generation length.

This is a *regression* gate, not a quality judgement. An 82M-parameter model
fine-tuned for three minutes writes mediocre text, and asserting otherwise would
produce a test that fails for the wrong reason. What it does catch is the class of
change that makes the model collapse -- a broken prompt template, a bad decoding
default, a checkpoint that silently failed to load -- which is exactly what a gate
like this is for.

The prompts and the degeneration heuristics are shared with the evaluation report, so
this test and the qualitative section of the README cannot drift apart.
"""

from __future__ import annotations

import pytest

from src.evaluation.prompts import (
    EVAL_PROMPTS,
    distinct_token_ratio,
    is_degenerate,
    repeated_ngram_ratio,
)
from src.generate import GenerationSettings, generate_for_instruction

MAX_NEW_TOKENS = 96
SEED = 1234


@pytest.fixture(scope="module")
def gate_outputs(eval_model):
    """Generate once for all prompts; the assertions below then slice into this."""
    model, tokenizer, source = eval_model
    settings = GenerationSettings(
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        repetition_penalty=1.1,
        seed=SEED,
    )
    return {
        category: generate_for_instruction(
            model, tokenizer, instruction, context, settings
        )
        for category, instruction, context in EVAL_PROMPTS
    }


def test_the_prompt_set_is_the_right_size():
    """The assignment asks for 5-10 prompts covering the dataset's task types."""
    assert 5 <= len(EVAL_PROMPTS) <= 10
    categories = {c for c, _, _ in EVAL_PROMPTS}
    assert len(categories) == len(EVAL_PROMPTS), "categories must be distinct"


@pytest.mark.parametrize("category,instruction,context", EVAL_PROMPTS)
def test_every_prompt_produces_non_empty_output(gate_outputs, category, instruction, context):
    assert gate_outputs[category].strip(), f"{category}: produced no output"


@pytest.mark.parametrize("category,instruction,context", EVAL_PROMPTS)
def test_no_prompt_collapses_into_a_repetition_loop(gate_outputs, category, instruction, context):
    output = gate_outputs[category]
    ratio = repeated_ngram_ratio(output)
    distinct = distinct_token_ratio(output)
    assert not is_degenerate(output), (
        f"{category}: degenerate output "
        f"(repeated 4-gram ratio {ratio:.2f}, distinct-token ratio {distinct:.2f}): "
        f"{output[:160]!r}"
    )


@pytest.mark.parametrize("category,instruction,context", EVAL_PROMPTS)
def test_output_respects_the_length_cap(gate_outputs, eval_model, category, instruction, context):
    _, tokenizer, _ = eval_model
    n_tokens = len(tokenizer(gate_outputs[category], add_special_tokens=False)["input_ids"])
    assert n_tokens <= MAX_NEW_TOKENS


def test_outputs_are_not_all_identical(gate_outputs):
    """Eight different prompts giving one answer means the prompt is being ignored."""
    assert len(set(gate_outputs.values())) > 1


def test_whole_gate_passes_for_every_prompt(gate_outputs):
    """Aggregate view, so a failure names every bad prompt at once."""
    failures = {
        category: output[:120]
        for category, output in gate_outputs.items()
        if is_degenerate(output)
    }
    assert not failures, f"{len(failures)} prompt(s) produced degenerate output: {failures}"


def test_degeneracy_heuristics_flag_known_bad_output():
    """The gate must be capable of failing -- verified against synthetic collapse."""
    assert is_degenerate("")
    assert is_degenerate("the the the the the the the the the the the the")
    assert is_degenerate("I think that. " * 20)
    assert not is_degenerate(
        "The Eiffel Tower is 330 metres tall and was completed in 1889 for the "
        "World's Fair held in Paris that year."
    )


def test_repeated_ngram_ratio_behaves_at_the_boundaries():
    assert repeated_ngram_ratio("") == 0.0
    assert repeated_ngram_ratio("one two three") == 0.0          # shorter than n
    assert repeated_ngram_ratio("a b c d " * 10) > 0.8
    assert distinct_token_ratio("") == 0.0
    assert distinct_token_ratio("a b c d") == 1.0
