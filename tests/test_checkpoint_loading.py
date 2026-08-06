"""Regression tests for checkpoint loading.

Both cases here are bugs that actually occurred during development:

1. **minGPT architecture registration.** ``AutoConfig.register("mingpt", ...)`` used to
   live in ``src/model/build.py``. Loading a from-scratch checkpoint therefore only
   worked for callers that happened to import that module first; a caller that went
   straight through ``src.generate`` got "Transformers does not recognize this
   architecture". Registration now happens on import of ``src.model.mingpt``.

2. **LoRA checkpoints.** A PEFT run saves only ``adapter_model.safetensors`` plus an
   ``adapter_config.json`` naming its base -- ``AutoModelForCausalLM.from_pretrained``
   cannot read that directly, so the loader has to reassemble base + adapter.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_mingpt_registers_itself_on_import():
    """Importing the model module alone must be enough for Auto* to resolve it."""
    from transformers import AutoConfig

    from src.model.mingpt import MinGPTConfig  # noqa: F401  (import side effect)

    config = AutoConfig.for_model("mingpt")
    assert isinstance(config, MinGPTConfig)


def test_generate_module_can_resolve_mingpt_without_importing_build():
    """The exact import path that used to fail, exercised in a clean interpreter.

    Run as a subprocess so it cannot be masked by another test having already imported
    ``src.model.build`` into this process.
    """
    code = (
        "import src.generate;"
        "from transformers import AutoConfig;"
        "c = AutoConfig.for_model('mingpt');"
        "print(type(c).__name__)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "MinGPTConfig" in result.stdout


def test_scratch_checkpoint_round_trips(tmp_path, tokenizer):
    """Save and reload a from-scratch model through the public loader."""
    from src.generate import GenerationSettings, generate, load_for_inference
    from src.model.build import build_scratch_model

    model = build_scratch_model("gpt-micro", tokenizer, block_size=64)
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)

    reloaded, reloaded_tokenizer = load_for_inference(str(tmp_path), device="cpu")
    assert reloaded.config.model_type == "mingpt"
    assert reloaded.config.n_layer == model.config.n_layer
    assert reloaded.num_parameters() == model.num_parameters()

    output = generate(
        reloaded, reloaded_tokenizer, "Hello",
        GenerationSettings(max_new_tokens=8, seed=0),
    )
    assert isinstance(output, str)


def test_reloaded_scratch_model_produces_identical_logits(tmp_path, tokenizer):
    """Weights must survive the round-trip, not just the shapes."""
    from src.generate import load_for_inference
    from src.model.build import build_scratch_model

    model = build_scratch_model("gpt-micro", tokenizer, block_size=64).cpu()
    model.eval()
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)

    reloaded, _ = load_for_inference(str(tmp_path), device="cpu")

    ids = torch.randint(0, 1000, (1, 16))
    with torch.no_grad():
        before = model(input_ids=ids).logits
        after = reloaded(input_ids=ids).logits
    assert torch.allclose(before, after, atol=1e-5)


@pytest.mark.skipif(
    not (REPO_ROOT / "artifacts" / "lora" / "final" / "adapter_config.json").exists(),
    reason="no LoRA checkpoint present; run `python -m src.train --use-lora` first",
)
def test_lora_checkpoint_loads_and_merges():
    from src.generate import GenerationSettings, generate, load_for_inference

    path = REPO_ROOT / "artifacts" / "lora" / "final"
    adapter_config = json.loads((path / "adapter_config.json").read_text())
    assert adapter_config["r"] == 16
    assert set(adapter_config["target_modules"]) == {"c_attn", "c_proj"}

    model, tokenizer = load_for_inference(str(path), device="cpu")
    # merge_and_unload should leave a plain transformers model, not a PEFT wrapper.
    assert not hasattr(model, "peft_config")

    output = generate(
        model, tokenizer, "What is the capital of France?",
        GenerationSettings(max_new_tokens=16, seed=0),
    )
    assert isinstance(output, str) and output.strip()
