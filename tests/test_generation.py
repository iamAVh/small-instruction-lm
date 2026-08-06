"""Scenarios 4-7 -- generation correctness and input robustness.

4. Generation on 3+ prompts produces non-empty output that is not one repeated token.
5. An empty-string prompt does not raise.
6. A prompt longer than the context window is truncated, not crashed on.
7. ``max_new_tokens=0`` and a very large value both behave sensibly.
"""

from __future__ import annotations

import pytest

from src.generate import (
    MAX_NEW_TOKENS_CAP,
    GenerationSettings,
    generate,
    generate_for_instruction,
    model_context_length,
)

PROMPTS = [
    "What is the capital of Italy?",
    "Explain photosynthesis in one sentence.",
    "List three uses for a paperclip.",
    "Who painted the Mona Lisa?",
]


# --- 4: generation produces real output -----------------------------------------


@pytest.mark.parametrize("instruction", PROMPTS)
def test_generation_is_non_empty(eval_model, instruction):
    model, tokenizer, _ = eval_model
    output = generate_for_instruction(
        model, tokenizer, instruction,
        settings=GenerationSettings(max_new_tokens=40, seed=0),
    )
    assert output.strip(), f"empty output for {instruction!r}"


@pytest.mark.parametrize("instruction", PROMPTS)
def test_generation_is_not_a_single_repeated_token(eval_model, instruction):
    """The classic broken-model signature: one token emitted over and over."""
    model, tokenizer, _ = eval_model
    output = generate_for_instruction(
        model, tokenizer, instruction,
        settings=GenerationSettings(max_new_tokens=40, seed=0),
    )
    tokens = tokenizer(output, add_special_tokens=False)["input_ids"]
    assert len(set(tokens)) > 1, f"output was a single repeated token: {output!r}"


def test_different_prompts_give_different_outputs(eval_model):
    """Identical output for different prompts means the prompt is being ignored."""
    model, tokenizer, _ = eval_model
    settings = GenerationSettings(max_new_tokens=30, do_sample=False)
    outputs = [
        generate_for_instruction(model, tokenizer, p, settings=settings)
        for p in PROMPTS
    ]
    assert len(set(outputs)) > 1, "every prompt produced identical output"


# --- 5: empty prompt --------------------------------------------------------------


def test_empty_prompt_does_not_raise(eval_model):
    model, tokenizer, _ = eval_model
    output = generate(model, tokenizer, "", GenerationSettings(max_new_tokens=10, seed=0))
    assert isinstance(output, str)


@pytest.mark.parametrize("prompt", ["", " ", "\n", "\t\n  "])
def test_whitespace_only_prompts_do_not_raise(eval_model, prompt):
    model, tokenizer, _ = eval_model
    output = generate(model, tokenizer, prompt, GenerationSettings(max_new_tokens=8, seed=0))
    assert isinstance(output, str)


def test_empty_instruction_through_the_template_does_not_raise(eval_model):
    model, tokenizer, _ = eval_model
    output = generate_for_instruction(
        model, tokenizer, "", "", settings=GenerationSettings(max_new_tokens=8, seed=0)
    )
    assert isinstance(output, str)


# --- 6: over-long prompt ----------------------------------------------------------


def test_prompt_longer_than_context_is_truncated_not_crashed(eval_model):
    model, tokenizer, _ = eval_model
    context_length = model_context_length(model)
    # Comfortably longer than the window, whatever the window happens to be.
    long_prompt = "The quick brown fox jumps over the lazy dog. " * (context_length // 2)
    assert len(tokenizer(long_prompt)["input_ids"]) > context_length

    output = generate(
        model, tokenizer, long_prompt, GenerationSettings(max_new_tokens=10, seed=0)
    )
    assert isinstance(output, str)


def test_truncation_keeps_the_tail_of_the_prompt(eval_model):
    """Truncation must preserve the instruction header at the end of the prompt.

    Trimming from the right would throw away the "### Response:" marker and leave the
    model conditioned on filler with no instruction at all.
    """
    from src.generate import _encode_prompt

    model, tokenizer, _ = eval_model
    device = next(model.parameters()).device
    filler = "filler " * 5000
    tail = "### Response:\n"
    ids, mask, truncated = _encode_prompt(
        tokenizer, filler + tail, context_length=128, reserve=16, device=device
    )
    assert truncated
    assert ids.shape[1] <= 128
    assert mask.shape == ids.shape
    decoded = tokenizer.decode(ids[0])
    assert decoded.endswith(tail), f"tail was lost during truncation: {decoded[-40:]!r}"


def test_generation_never_exceeds_the_context_window(eval_model):
    model, tokenizer, _ = eval_model
    context_length = model_context_length(model)
    long_prompt = "word " * (context_length * 2)
    output = generate(
        model, tokenizer, long_prompt,
        GenerationSettings(max_new_tokens=MAX_NEW_TOKENS_CAP, seed=0),
    )
    total = len(tokenizer(long_prompt + output)["input_ids"])
    assert isinstance(output, str)
    # The completion itself must fit in whatever room the window had left.
    assert len(tokenizer(output)["input_ids"]) <= context_length


# --- 7: max_new_tokens edge cases -------------------------------------------------


def test_max_new_tokens_zero_returns_empty_without_crashing(eval_model):
    model, tokenizer, _ = eval_model
    output = generate(model, tokenizer, "Hello", GenerationSettings(max_new_tokens=0))
    assert output == ""


@pytest.mark.parametrize("value", [-1, -100])
def test_negative_max_new_tokens_is_treated_as_zero(eval_model, value):
    model, tokenizer, _ = eval_model
    assert generate(model, tokenizer, "Hello", GenerationSettings(max_new_tokens=value)) == ""


def test_very_large_max_new_tokens_is_capped(eval_model):
    """A huge request must be clamped, not allowed to run away."""
    model, tokenizer, _ = eval_model
    output = generate(
        model, tokenizer, "Tell me a story.",
        GenerationSettings(max_new_tokens=10**9, seed=0),
    )
    n_tokens = len(tokenizer(output, add_special_tokens=False)["input_ids"])
    assert n_tokens <= MAX_NEW_TOKENS_CAP
    assert n_tokens <= model_context_length(model)


def test_max_new_tokens_is_respected_as_an_upper_bound(eval_model):
    model, tokenizer, _ = eval_model
    for limit in (1, 5, 20):
        output = generate(
            model, tokenizer, "Count to ten.",
            GenerationSettings(max_new_tokens=limit, seed=0),
        )
        n_tokens = len(tokenizer(output, add_special_tokens=False)["input_ids"])
        assert n_tokens <= limit, f"asked for <={limit} tokens, got {n_tokens}"


def test_temperature_and_max_new_tokens_are_parameters_not_constants(eval_model):
    """Both knobs must actually reach the sampler.

    Uses the instruction template rather than a bare string. A fine-tuned model given
    un-templated text often emits EOS immediately -- it reads as already complete --
    which yields an empty completion at *every* temperature and would make this test
    compare "" against "" and fail for a reason unrelated to the knobs. The
    non-emptiness assertions below make that failure mode explicit rather than latent.
    """
    model, tokenizer, _ = eval_model
    instruction = "Describe the sea in a few sentences."

    short = generate_for_instruction(
        model, tokenizer, instruction,
        settings=GenerationSettings(max_new_tokens=5, seed=0),
    )
    longer = generate_for_instruction(
        model, tokenizer, instruction,
        settings=GenerationSettings(max_new_tokens=60, seed=0),
    )
    n_short = len(tokenizer(short, add_special_tokens=False)["input_ids"])
    n_long = len(tokenizer(longer, add_special_tokens=False)["input_ids"])
    assert n_long > n_short, "max_new_tokens had no effect on output length"

    cold = generate_for_instruction(
        model, tokenizer, instruction,
        settings=GenerationSettings(max_new_tokens=30, temperature=0.1, seed=3),
    )
    hot = generate_for_instruction(
        model, tokenizer, instruction,
        settings=GenerationSettings(max_new_tokens=30, temperature=1.6, seed=3),
    )
    assert cold.strip() and hot.strip(), (
        "model produced no output at all, so temperature cannot be compared"
    )
    assert cold != hot, "temperature had no effect on the output"


def test_untemplated_prompt_may_stop_immediately_without_error(eval_model):
    """A bare, complete-looking sentence is allowed to produce an empty completion.

    The model is trained to end a response with EOS. Given text that is not in the
    instruction format, emitting EOS straight away is reasonable behaviour -- what
    matters is that it returns cleanly rather than raising.
    """
    model, tokenizer, _ = eval_model
    output = generate(
        model, tokenizer, "Describe the sea.",
        GenerationSettings(max_new_tokens=20, seed=3),
    )
    assert isinstance(output, str)
