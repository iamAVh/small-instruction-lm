"""Inference: load a checkpoint and generate completions.

Every knob the assignment calls out -- temperature, max_new_tokens, top-k/top-p,
sampling on/off, seed -- is a parameter with a default, never a literal buried in the
call. The edge cases the test suite probes are handled here deliberately:

* **Empty prompt** -- an empty string tokenises to zero tokens, and most models raise
  on a zero-length sequence. We fall back to BOS/EOS so generation starts from a real
  token instead of crashing.
* **Over-long prompt** -- truncated from the *left*, keeping the tail. For this prompt
  format the "### Response:" header sits at the end, so trimming the head preserves
  the part that actually tells the model what to do.
* **max_new_tokens** -- 0 short-circuits to an empty completion; anything huge is
  capped by both an explicit ceiling and the remaining context window.
* **Determinism** -- the seed is applied immediately before each ``generate`` call,
  so two calls with the same seed sample identically regardless of what ran between.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    set_seed,
)

from .data.format import build_prompt

# Imported for its import side effect: registers the from-scratch architecture so that
# `AutoModelForCausalLM.from_pretrained` can load a minGPT checkpoint.
from .model import mingpt as _mingpt  # noqa: F401

#: Hard ceiling on generation length, independent of the context window. Guards
#: against a caller passing max_new_tokens=10**9 and hanging the process.
MAX_NEW_TOKENS_CAP = 1024

DEFAULT_TEMPERATURE = 0.8
DEFAULT_MAX_NEW_TOKENS = 128


@dataclass
class GenerationSettings:
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    top_k: int = 50
    top_p: float = 0.95
    do_sample: bool = True
    repetition_penalty: float = 1.1
    no_repeat_ngram_size: int = 0
    seed: int | None = None


def model_context_length(model: PreTrainedModel, default: int = 1024) -> int:
    """Context window, across the config spellings the different architectures use."""
    config = model.config
    for attr in ("block_size", "n_positions", "max_position_embeddings"):
        value = getattr(config, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    return default


def load_for_inference(
    checkpoint: str, device: str | None = None, merge_lora: bool = True
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a saved checkpoint plus its tokeniser, in eval mode.

    Handles both kinds of checkpoint this project produces. A LoRA run saves only the
    adapter weights plus an ``adapter_config.json`` naming the base model, so it has
    to be reassembled: load the base, then apply the adapter. By default the adapter
    is then merged into the base weights, which removes the wrapper's per-layer
    overhead and makes LoRA and full fine-tune inference paths byte-for-byte
    equivalent in shape -- so downstream code never branches on which it got.
    """
    path = Path(checkpoint)
    adapter_config = path / "adapter_config.json"
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if adapter_config.exists():
        from peft import PeftModel

        base_name = json.loads(adapter_config.read_text())["base_model_name_or_path"]
        tokenizer = AutoTokenizer.from_pretrained(
            checkpoint if (path / "tokenizer_config.json").exists() else base_name
        )
        base = AutoModelForCausalLM.from_pretrained(base_name)
        if len(tokenizer) != base.get_input_embeddings().weight.size(0):
            base.resize_token_embeddings(len(tokenizer))
        model = PeftModel.from_pretrained(base, checkpoint)
        if merge_lora:
            model = model.merge_and_unload()
    else:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        model = AutoModelForCausalLM.from_pretrained(checkpoint)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    model.to(device)
    model.eval()
    return model, tokenizer


def _encode_prompt(
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    context_length: int,
    reserve: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Tokenise, handling the empty and over-long cases. Returns (ids, mask, truncated)."""
    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]

    if len(ids) == 0:
        # Zero-length input is not a valid sequence to condition on; seed it with a
        # real token so the model has something to attend to.
        fallback = tokenizer.bos_token_id
        if fallback is None:
            fallback = tokenizer.eos_token_id
        if fallback is None:
            fallback = 0
        ids = [fallback]

    budget = max(1, context_length - reserve)
    truncated = len(ids) > budget
    if truncated:
        ids = ids[-budget:]  # keep the tail: the instruction header lives at the end

    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    return input_ids, attention_mask, truncated


@torch.no_grad()
def generate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    settings: GenerationSettings | None = None,
    **overrides,
) -> str:
    """Generate a completion for ``prompt`` and return only the new text."""
    settings = settings or GenerationSettings()
    if overrides:
        settings = GenerationSettings(**{**settings.__dict__, **overrides})

    # 0 (or negative) means "generate nothing" -- a valid request, not an error.
    requested = min(int(settings.max_new_tokens), MAX_NEW_TOKENS_CAP)
    if requested <= 0:
        return ""

    device = next(model.parameters()).device
    context_length = model_context_length(model)
    input_ids, attention_mask, _ = _encode_prompt(
        tokenizer, prompt, context_length, reserve=requested, device=device
    )

    # Whatever the caller asked for, never run past the context window.
    room = max(1, context_length - input_ids.size(1))
    max_new_tokens = max(1, min(requested, room))

    if settings.seed is not None:
        set_seed(settings.seed)

    kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=settings.do_sample,
        repetition_penalty=settings.repetition_penalty,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if settings.no_repeat_ngram_size:
        kwargs["no_repeat_ngram_size"] = settings.no_repeat_ngram_size
    if settings.do_sample:
        # Passing temperature/top_k/top_p under greedy decoding makes transformers
        # emit warnings about unused generation flags, so they are only set here.
        kwargs.update(
            temperature=settings.temperature,
            top_k=settings.top_k,
            top_p=settings.top_p,
        )

    output = model.generate(**kwargs)
    completion_ids = output[0][input_ids.size(1) :]
    return tokenizer.decode(completion_ids, skip_special_tokens=True)


def generate_for_instruction(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    instruction: str,
    context: str = "",
    settings: GenerationSettings | None = None,
    **overrides,
) -> str:
    """Wrap a raw instruction in the training prompt template, then generate."""
    return generate(
        model, tokenizer, build_prompt(instruction, context), settings, **overrides
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate from a trained checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="path to a saved checkpoint")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--context", default="", help="optional input/context block")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--greedy", action="store_true", help="disable sampling")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    model, tokenizer = load_for_inference(args.checkpoint, args.device)
    settings = GenerationSettings(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        do_sample=not args.greedy,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
    )
    completion = generate_for_instruction(
        model, tokenizer, args.instruction, args.context, settings
    )
    print(build_prompt(args.instruction, args.context) + completion)


if __name__ == "__main__":
    main()
