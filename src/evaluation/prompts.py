"""Held-out evaluation prompts and the degeneration heuristics used to score them.

The prompts are written by hand rather than sampled from the validation split, for
two reasons: they cover all eight Dolly categories evenly (the dataset itself is
skewed heavily towards open_qa), and being fixed strings they make the quality gate
reproducible across runs. None of them appear in the training data.

This module is imported by both the evaluation report and the test suite, so the
"lightweight quality gate" in the tests and the qualitative section of the report are
literally the same prompts.
"""

from __future__ import annotations

from collections import Counter

#: (category, instruction, context) -- context is "" for the open-ended categories.
EVAL_PROMPTS: list[tuple[str, str, str]] = [
    (
        "open_qa",
        "Why do leaves change colour in autumn?",
        "",
    ),
    (
        "closed_qa",
        "Based on the passage, how tall is the tower and when was it completed?",
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in "
        "Paris, France. It is 330 metres tall and was completed in 1889 as the "
        "centrepiece of the 1889 World's Fair.",
    ),
    (
        "brainstorming",
        "Give me five ideas for a weekend project I could build with a Raspberry Pi.",
        "",
    ),
    (
        "classification",
        "Classify each of the following as either a fruit or a vegetable: carrot, "
        "apple, spinach, banana, potato.",
        "",
    ),
    (
        "summarization",
        "Summarise the following paragraph in one sentence.",
        "Photosynthesis is the process by which green plants, algae and some "
        "bacteria convert light energy into chemical energy. During this process, "
        "carbon dioxide and water are transformed into glucose and oxygen using "
        "energy captured from sunlight by the pigment chlorophyll. The oxygen is "
        "released into the atmosphere as a by-product.",
    ),
    (
        "information_extraction",
        "Extract the names of the planets mentioned in this passage as a "
        "comma-separated list.",
        "The inner solar system contains Mercury, Venus, Earth and Mars, while the "
        "outer solar system is dominated by the gas giants Jupiter and Saturn.",
    ),
    (
        "creative_writing",
        "Write a short poem about a lighthouse in a storm.",
        "",
    ),
    (
        "general_qa",
        "What are some things to consider when adopting a rescue dog?",
        "",
    ),
]


def repeated_ngram_ratio(text: str, n: int = 4) -> float:
    """Fraction of n-grams that are duplicates. 0.0 means every n-gram is unique.

    Degenerate small-model output ("I think I think I think ...") pushes this towards
    1.0 long before a human would call the text good, which makes it a usable
    regression signal even when the underlying text is weak.
    """
    tokens = text.split()
    if len(tokens) < n + 1:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    counts = Counter(ngrams)
    duplicates = sum(c - 1 for c in counts.values())
    return duplicates / len(ngrams)


def distinct_token_ratio(text: str) -> float:
    """Unique whitespace tokens / total. Near 0 means a single repeated token."""
    tokens = text.split()
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def is_degenerate(
    text: str, max_repeat_ratio: float = 0.5, min_distinct_ratio: float = 0.25
) -> bool:
    """Heuristic 'is this output a repetition loop?'.

    Thresholds are deliberately loose. The goal is to catch a model that has collapsed
    -- not to judge writing quality, which is not something a 82M-parameter model
    fine-tuned for minutes is going to win on anyway.
    """
    if not text.strip():
        return True
    return (
        repeated_ngram_ratio(text) > max_repeat_ratio
        or distinct_token_ratio(text) < min_distinct_ratio
    )
