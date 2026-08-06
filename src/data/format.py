"""Prompt/completion templating for Dolly-15k.

Dolly rows are ``{instruction, context, response, category}``. ``context`` is empty
for roughly half the dataset, so there are two templates rather than one template
with a blank section -- a stray "### Input:\n\n" header teaches the model that an
empty input block is normal, which then shows up at inference time.

The response-header string is the single source of truth for where the prompt ends
and the completion begins. Training masks the prompt (see ``build.py``) and
inference stops the prompt exactly there, so both paths import ``RESPONSE_HEADER``
instead of hardcoding the marker twice.
"""

from __future__ import annotations

INSTRUCTION_HEADER = "### Instruction:\n"
INPUT_HEADER = "### Input:\n"
RESPONSE_HEADER = "### Response:\n"

PROMPT_WITH_CONTEXT = (
    f"{INSTRUCTION_HEADER}{{instruction}}\n\n"
    f"{INPUT_HEADER}{{context}}\n\n"
    f"{RESPONSE_HEADER}"
)

PROMPT_NO_CONTEXT = f"{INSTRUCTION_HEADER}{{instruction}}\n\n{RESPONSE_HEADER}"


def build_prompt(instruction: str, context: str | None = None) -> str:
    """Render the prompt half of a training example (everything the model reads)."""
    instruction = (instruction or "").strip()
    context = (context or "").strip()
    if context:
        return PROMPT_WITH_CONTEXT.format(instruction=instruction, context=context)
    return PROMPT_NO_CONTEXT.format(instruction=instruction)


def build_completion(response: str) -> str:
    """Render the completion half (everything the model is scored on)."""
    return (response or "").strip()


def build_text(instruction: str, context: str | None, response: str) -> str:
    """Full prompt+completion string, for eyeballing examples and for perplexity."""
    return build_prompt(instruction, context) + build_completion(response)
