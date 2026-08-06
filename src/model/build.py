"""Model and tokeniser construction for both options.

Option B (primary): fine-tune a small open checkpoint, optionally with LoRA.
Option A (appendix): a from-scratch minGPT at gpt-micro / gpt-mini scale.

Both return a plain ``PreTrainedModel``, so ``train.py``, ``generate.py`` and the
test suite never branch on which option produced the model.
"""

from __future__ import annotations

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

# Importing mingpt registers the architecture with AutoModelForCausalLM, so a
# from-scratch checkpoint reloads through the same from_pretrained call as a
# fine-tuned one.
from .mingpt import MINGPT_SIZES, MinGPTConfig, MinGPTForCausalLM

DEFAULT_BASE_MODEL = "distilgpt2"


def build_tokenizer(base_model: str = DEFAULT_BASE_MODEL) -> PreTrainedTokenizerBase:
    """Load the tokeniser and guarantee a pad token exists.

    GPT-2-family tokenisers ship without a pad token. Aliasing pad to EOS is the
    conventional fix; it is safe here only because the collator pads *labels* with
    -100 rather than with the pad id, so genuine EOS tokens still contribute loss.
    """
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Right padding: with a causal LM, left padding would put pad tokens before the
    # prompt and shift every learned position embedding during training.
    tokenizer.padding_side = "right"
    return tokenizer


def build_finetune_model(
    base_model: str = DEFAULT_BASE_MODEL,
    tokenizer: PreTrainedTokenizerBase | None = None,
    use_lora: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lora_target_modules: list[str] | None = None,
    dtype: torch.dtype | None = None,
) -> PreTrainedModel:
    """Option B: load a pretrained checkpoint, optionally wrapping it in LoRA."""
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype)

    if tokenizer is not None:
        # Only resizes when the tokeniser genuinely added tokens; resizing to an
        # unchanged length would still reinitialise the embedding matrix.
        if len(tokenizer) != model.get_input_embeddings().weight.size(0):
            model.resize_token_embeddings(len(tokenizer))
        if tokenizer.pad_token_id is not None:
            model.config.pad_token_id = tokenizer.pad_token_id

    if use_lora:
        from peft import LoraConfig, get_peft_model

        if lora_target_modules is None:
            # GPT-2 fuses q/k/v into a single Conv1D called c_attn; c_proj is the
            # attention output projection. Adapting both covers the whole attention
            # block, which is where instruction-following behaviour is learned.
            lora_target_modules = ["c_attn", "c_proj"]
        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=lora_target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_config)

    return model


def build_scratch_model(
    size: str = "gpt-mini",
    tokenizer: PreTrainedTokenizerBase | None = None,
    block_size: int = 512,
    max_params: int = 50_000_000,
) -> MinGPTForCausalLM:
    """Option A: a randomly-initialised minGPT, with the parameter ceiling enforced."""
    if size not in MINGPT_SIZES:
        raise ValueError(f"unknown size {size!r}; pick one of {list(MINGPT_SIZES)}")

    vocab_size = len(tokenizer) if tokenizer is not None else 50257
    config = MinGPTConfig.from_size(size, vocab_size=vocab_size, block_size=block_size)
    if tokenizer is not None:
        config.bos_token_id = tokenizer.bos_token_id
        config.eos_token_id = tokenizer.eos_token_id
        config.pad_token_id = tokenizer.pad_token_id

    model = MinGPTForCausalLM(config)

    n_params = model.num_parameters()
    if n_params > max_params:
        raise ValueError(
            f"{size} has {n_params:,} parameters, over the {max_params:,} ceiling"
        )
    return model


def parameter_summary(model: PreTrainedModel) -> dict[str, int | float]:
    """Total / trainable parameter counts -- reported at the top of every run."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "trainable_pct": round(100.0 * trainable / total, 4) if total else 0.0,
    }
