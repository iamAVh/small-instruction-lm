"""Shared fixtures.

Two principles shape this file:

1. **The suite must run fast enough to be run often.** Anything that would need the
   full 13k-row training set or a multi-minute training run is scoped down -- the
   pipeline tests use a 2,000-row slice, and the model fixtures are a 2-layer minGPT
   rather than the real checkpoint.
2. **`pytest tests/` must work whether or not training has been run.** The tests that
   genuinely need a *trained* model resolve one via ``eval_model``: the project
   checkpoint if it exists, otherwise the pretrained base model. Either way the
   assertions run for real rather than being skipped.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from datasets import Dataset

from src.data.load import DOLLY_REPO, load_normalised
from src.generate import load_for_inference
from src.model.build import DEFAULT_BASE_MODEL, build_finetune_model, build_tokenizer
from src.model.mingpt import MinGPTConfig, MinGPTForCausalLM

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = REPO_ROOT / "artifacts" / "finetune" / "final"

#: Rows sampled from the real dataset for pipeline tests. Large enough that the
#: split, the duplicate filter and the category breakdown all have something to bite
#: on; small enough that the whole suite stays quick.
PIPELINE_SAMPLE_ROWS = 2000


@pytest.fixture(scope="session")
def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="session")
def tokenizer():
    return build_tokenizer(DEFAULT_BASE_MODEL)


@pytest.fixture(scope="session")
def raw_dataset() -> Dataset:
    """A deterministic slice of the real dataset, normalised."""
    full = load_normalised(DOLLY_REPO)
    return full.select(range(min(PIPELINE_SAMPLE_ROWS, len(full))))


@pytest.fixture
def tiny_model(tokenizer, device) -> MinGPTForCausalLM:
    """A freshly-initialised 2-layer minGPT -- small enough to train inside a test."""
    config = MinGPTConfig(
        vocab_size=len(tokenizer),
        block_size=64,
        n_layer=2,
        n_head=2,
        n_embd=64,
        embd_pdrop=0.0,
        resid_pdrop=0.0,
        attn_pdrop=0.0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
    )
    return MinGPTForCausalLM(config).to(device)


@pytest.fixture(scope="session")
def eval_model(device):
    """A *trained* model plus tokeniser, for the generation-quality tests.

    Resolution order:
      1. ``$SLM_CHECKPOINT`` if set,
      2. the project's own checkpoint at ``artifacts/finetune/final``,
      3. the pretrained base model.

    Falling back to the base model rather than skipping means a fresh clone still
    exercises tests 4 and 10 for real -- they check that generation is wired up and
    not degenerate, which is a property of the code as much as of the weights.
    """
    override = os.environ.get("SLM_CHECKPOINT")
    candidate = Path(override) if override else DEFAULT_CHECKPOINT

    if candidate.exists():
        model, tok = load_for_inference(str(candidate))
        return model, tok, str(candidate)

    tok = build_tokenizer(DEFAULT_BASE_MODEL)
    model = build_finetune_model(DEFAULT_BASE_MODEL, tok)
    model.to(device)
    model.eval()
    return model, tok, DEFAULT_BASE_MODEL


@pytest.fixture(scope="session")
def sample_texts() -> list[str]:
    """Assorted strings for tokeniser round-trip checks, including awkward ones."""
    return [
        "The quick brown fox jumps over the lazy dog.",
        "### Instruction:\nSummarise this.\n\n### Response:\n",
        "Numbers: 1, 2.5, -3, 1e10 and symbols: @#$%^&*()[]{}",
        "Multi\nline\ttext with  irregular   spacing",
        "Unicode: café, naïve, 東京, emoji 🚀 and maths ∑∫≈",
        "a",
        "   leading and trailing whitespace   ",
    ]
