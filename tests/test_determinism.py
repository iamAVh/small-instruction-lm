"""Scenarios 8-9 -- determinism and correctly-seeded sampling.

8. Same seed + same prompt + greedy decoding gives byte-identical output twice.
9. Stochastic decoding gives the same output for the same seed and different output
   across different seeds.

Scenario 9 is the more interesting of the two: it fails in *both* directions. If
sampling is silently deterministic (temperature ignored, or argmax taken anyway) the
different-seed assertion fails. If the seed is never applied, the same-seed assertion
fails. Only correctly-plumbed seeding passes both.
"""

from __future__ import annotations

import pytest

from src.generate import GenerationSettings, generate, generate_for_instruction

PROMPT = "Explain why the sky appears blue."


# --- 8: greedy determinism --------------------------------------------------------


def test_greedy_decoding_is_byte_identical_across_calls(eval_model):
    model, tokenizer, _ = eval_model
    settings = GenerationSettings(max_new_tokens=40, do_sample=False, seed=42)
    first = generate(model, tokenizer, PROMPT, settings)
    second = generate(model, tokenizer, PROMPT, settings)
    assert first == second
    assert first.encode("utf-8") == second.encode("utf-8")


def test_greedy_is_deterministic_even_without_a_seed(eval_model):
    """Greedy decoding takes the argmax, so it should not depend on RNG state at all."""
    model, tokenizer, _ = eval_model
    settings = GenerationSettings(max_new_tokens=30, do_sample=False, seed=None)
    assert generate(model, tokenizer, PROMPT, settings) == generate(
        model, tokenizer, PROMPT, settings
    )


def test_greedy_determinism_survives_sampling_in_between(eval_model):
    """A sampling call between two greedy calls must not perturb them.

    This catches a seed applied once at import time rather than per call.
    """
    model, tokenizer, _ = eval_model
    greedy = GenerationSettings(max_new_tokens=30, do_sample=False, seed=7)
    first = generate(model, tokenizer, PROMPT, greedy)
    generate(model, tokenizer, "Something else entirely.",
             GenerationSettings(max_new_tokens=30, do_sample=True, seed=999))
    second = generate(model, tokenizer, PROMPT, greedy)
    assert first == second


@pytest.mark.parametrize("instruction", ["What is gravity?", "Name a colour."])
def test_greedy_determinism_through_the_instruction_template(eval_model, instruction):
    model, tokenizer, _ = eval_model
    settings = GenerationSettings(max_new_tokens=25, do_sample=False, seed=11)
    first = generate_for_instruction(model, tokenizer, instruction, settings=settings)
    second = generate_for_instruction(model, tokenizer, instruction, settings=settings)
    assert first == second


# --- 9: seeded sampling -----------------------------------------------------------


def test_same_seed_gives_the_same_sampled_output(eval_model):
    model, tokenizer, _ = eval_model
    settings = GenerationSettings(max_new_tokens=40, do_sample=True, temperature=1.0, seed=123)
    assert generate(model, tokenizer, PROMPT, settings) == generate(
        model, tokenizer, PROMPT, settings
    )


def test_different_seeds_give_different_sampled_output(eval_model):
    """Guards against sampling that is silently deterministic."""
    model, tokenizer, _ = eval_model

    def sample(seed: int) -> str:
        return generate(
            model, tokenizer, PROMPT,
            GenerationSettings(max_new_tokens=40, do_sample=True, temperature=1.0, seed=seed),
        )

    outputs = {sample(seed) for seed in (1, 2, 3, 4, 5)}
    assert len(outputs) > 1, "every seed produced identical output -- sampling is not random"


def test_sampling_is_reproducible_after_an_intervening_call(eval_model):
    """The seed must be applied per call, not once globally."""
    model, tokenizer, _ = eval_model
    settings = GenerationSettings(max_new_tokens=30, do_sample=True, temperature=1.0, seed=555)
    first = generate(model, tokenizer, PROMPT, settings)
    generate(model, tokenizer, "An unrelated prompt.",
             GenerationSettings(max_new_tokens=30, do_sample=True, temperature=1.0, seed=1))
    second = generate(model, tokenizer, PROMPT, settings)
    assert first == second


def test_unseeded_sampling_is_not_pinned_to_one_output(eval_model):
    """Without a seed, repeated sampling should vary -- otherwise it is not sampling."""
    model, tokenizer, _ = eval_model
    settings = GenerationSettings(
        max_new_tokens=40, do_sample=True, temperature=1.2, seed=None
    )
    outputs = {generate(model, tokenizer, PROMPT, settings) for _ in range(5)}
    assert len(outputs) > 1


def test_sampling_and_greedy_are_distinguishable(eval_model):
    """If do_sample were ignored, these two would coincide for every seed."""
    model, tokenizer, _ = eval_model
    greedy = generate(
        model, tokenizer, PROMPT,
        GenerationSettings(max_new_tokens=40, do_sample=False, seed=0),
    )
    sampled = {
        generate(
            model, tokenizer, PROMPT,
            GenerationSettings(max_new_tokens=40, do_sample=True, temperature=1.3, seed=s),
        )
        for s in range(6)
    }
    assert any(s != greedy for s in sampled)
