"""Tests for the instruction-following rubric harness.

The rubrics are scoring logic, so they need testing like any other logic -- a check
that silently always passes would inflate every model's score and make the eval
worthless. Each primitive is tested against inputs that should pass and inputs that
should fail.
"""

from __future__ import annotations

import pytest

from src.evaluation.instruction_eval import (
    RUBRIC_PROMPTS,
    Check,
    contains_all,
    contains_any,
    does_not_echo,
    excludes,
    matches,
    max_sentences,
    min_list_items,
    non_degenerate,
    run_instruction_eval,
    word_count_between,
)


# --- the prompt set ---------------------------------------------------------------


def test_prompt_set_is_the_required_size():
    """The assignment asks for 10-20 prompt/rubric pairs."""
    assert 10 <= len(RUBRIC_PROMPTS) <= 20


def test_prompt_ids_are_unique():
    ids = [p.id for p in RUBRIC_PROMPTS]
    assert len(ids) == len(set(ids))


def test_every_prompt_has_checks():
    for prompt in RUBRIC_PROMPTS:
        assert prompt.checks, f"{prompt.id} has no checks"
        assert prompt.instruction.strip()


def test_every_prompt_has_a_content_check_beyond_the_generic_ones():
    """Each rubric must assert something task-specific.

    Every prompt automatically gets `non_degenerate` and `does_not_echo_instruction`.
    If a rubric had only those, a fluent off-topic answer would score 100%.
    """
    generic = {"non_degenerate", "does_not_echo_instruction"}
    for prompt in RUBRIC_PROMPTS:
        specific = [c for c in prompt.checks if c.name not in generic]
        assert specific, f"{prompt.id} has only generic checks"


def test_categories_span_multiple_task_types():
    assert len({p.category for p in RUBRIC_PROMPTS}) >= 5


# --- check primitives -------------------------------------------------------------


def test_contains_any():
    assert contains_any("paris", "london")("The capital is Paris.")
    assert contains_any("PARIS")("paris in lowercase")
    assert not contains_any("berlin")("The capital is Paris.")


def test_contains_all():
    assert contains_all("red", "green")("red and green")
    assert not contains_all("red", "blue")("red and green")


def test_excludes():
    assert excludes("\n-")("a plain sentence")
    assert not excludes("bad")("this is bad")


def test_min_list_items_counts_numbered_items():
    assert min_list_items(3)("1. one\n2. two\n3. three")
    assert min_list_items(3)("1) one\n2) two\n3) three")
    assert not min_list_items(4)("1. one\n2. two\n3. three")


def test_min_list_items_counts_bullets():
    assert min_list_items(2)("- alpha\n- beta")
    assert min_list_items(2)("• alpha\n• beta\n• gamma")


def test_min_list_items_falls_back_to_lines():
    assert min_list_items(3)("alpha\nbeta\ngamma")
    assert not min_list_items(3)("just one line")


def test_word_count_between():
    assert word_count_between(1, 5)("one two three")
    assert not word_count_between(1, 2)("one two three")
    assert not word_count_between(5, 10)("too short")


def test_max_sentences():
    assert max_sentences(1)("A single sentence.")
    assert max_sentences(2)("One. Two.")
    assert not max_sentences(1)("One. Two. Three.")


def test_matches_regex():
    assert matches(r",")("a, b, c")
    assert not matches(r"\d")("no digits here")


def test_non_degenerate():
    assert non_degenerate()("A perfectly ordinary sentence about cooking.")
    assert not non_degenerate()("")
    assert not non_degenerate()("the the the the the the the the the the")


def test_does_not_echo_flags_a_copied_instruction():
    instruction = "Summarise the following passage about photosynthesis in plants"
    echo = "Summarise the following passage about photosynthesis in plants"
    real = "Plants turn sunlight into sugar and release oxygen."
    assert not does_not_echo(instruction)(echo)
    assert does_not_echo(instruction)(real)


def test_does_not_echo_handles_empty_output():
    assert does_not_echo("some instruction")("")


# --- Check wrapper ----------------------------------------------------------------


def test_check_returns_false_instead_of_raising():
    """A buggy predicate must not abort a whole eval run."""

    def explode(_output: str) -> bool:
        raise RuntimeError("boom")

    assert Check("explodes", explode).run("anything") is False


def test_check_coerces_truthy_values_to_bool():
    assert Check("truthy", lambda o: len(o)).run("abc") is True
    assert Check("falsy", lambda o: len(o)).run("") is False


# --- runner -----------------------------------------------------------------------


def test_run_instruction_eval_produces_a_well_formed_report(eval_model):
    from src.generate import GenerationSettings

    model, tokenizer, _ = eval_model
    report = run_instruction_eval(
        model, tokenizer, GenerationSettings(max_new_tokens=32, seed=0)
    )

    assert 0.0 <= report["overall_score"] <= 1.0
    assert report["checks_total"] == sum(len(p.checks) for p in RUBRIC_PROMPTS)
    assert report["checks_passed"] <= report["checks_total"]
    assert len(report["results"]) == len(RUBRIC_PROMPTS)
    assert report["by_category"]

    for result in report["results"]:
        assert result["n_passed"] <= result["n_checks"]
        assert 0.0 <= result["score"] <= 1.0
        assert isinstance(result["output"], str)


def test_scoring_is_deterministic_for_a_fixed_seed(eval_model):
    from src.generate import GenerationSettings

    model, tokenizer, _ = eval_model
    settings = GenerationSettings(max_new_tokens=24, seed=99)
    first = run_instruction_eval(model, tokenizer, settings)
    second = run_instruction_eval(model, tokenizer, settings)
    assert first["checks_passed"] == second["checks_passed"]
    assert [r["output"] for r in first["results"]] == [
        r["output"] for r in second["results"]
    ]
