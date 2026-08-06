"""minGPT, wrapped in Hugging Face interfaces (Option A -- train from scratch).

The architecture is Karpathy's minGPT: pre-LayerNorm transformer blocks, causal
self-attention, learned position embeddings, GELU MLP with 4x expansion, untied
LM head, and minGPT's initialisation scheme (normal(0, 0.02), with residual
projections scaled by 1/sqrt(2 * n_layer)).

Rather than reimplement a training loop and a sampler for it, the model subclasses
``PreTrainedModel`` and ``GenerationMixin``. That buys ``Trainer``,
``save_pretrained``/``from_pretrained`` and ``.generate()`` for free, which means the
from-scratch model and the fine-tuned model go through *identical* training,
inference and test code -- so the Option A vs Option B comparison in the README is a
comparison of the models, not of two different harnesses.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.nn import functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.generation import GenerationMixin
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
from transformers.modeling_outputs import CausalLMOutput

#: Named scales from the minGPT repo. Both sit comfortably under the 50M-parameter
#: ceiling the assignment sets (see ``MinGPTForCausalLM.num_parameters``).
MINGPT_SIZES = {
    "gpt-micro": dict(n_layer=4, n_head=4, n_embd=128),
    "gpt-mini": dict(n_layer=6, n_head=6, n_embd=192),
}


class MinGPTConfig(PretrainedConfig):
    model_type = "mingpt"

    #: minGPT uses Karpathy's short names; the library's generation utilities look for
    #: the canonical ones. Mapping them keeps both spellings valid on one object.
    attribute_map = {
        "num_hidden_layers": "n_layer",
        "num_attention_heads": "n_head",
        "hidden_size": "n_embd",
        "max_position_embeddings": "block_size",
    }

    def __init__(
        self,
        vocab_size: int = 50257,
        block_size: int = 512,
        n_layer: int = 6,
        n_head: int = 6,
        n_embd: int = 192,
        embd_pdrop: float = 0.1,
        resid_pdrop: float = 0.1,
        attn_pdrop: float = 0.1,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd
        self.embd_pdrop = embd_pdrop
        self.resid_pdrop = resid_pdrop
        self.attn_pdrop = attn_pdrop
        # This model recomputes the full forward pass each step instead of caching
        # keys/values. At 22M parameters the saving is not worth the extra surface
        # area for bugs, and it must be off explicitly or generation tries to
        # allocate a cache this architecture never populates.
        kwargs.setdefault("use_cache", False)
        super().__init__(**kwargs)

    @classmethod
    def from_size(cls, size: str, **kwargs) -> "MinGPTConfig":
        if size not in MINGPT_SIZES:
            raise ValueError(f"unknown size {size!r}; pick one of {list(MINGPT_SIZES)}")
        return cls(**MINGPT_SIZES[size], **kwargs)


class CausalSelfAttention(nn.Module):
    """Multi-head masked self-attention.

    Uses ``scaled_dot_product_attention`` where available -- it is numerically
    equivalent to minGPT's explicit softmax(QK^T/sqrt(d)) but fuses the kernel, which
    matters on the Blackwell cards this was trained on.
    """

    def __init__(self, config: MinGPTConfig):
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError(
                f"n_embd ({config.n_embd}) must be divisible by n_head ({config.n_head})"
            )
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout_p = config.attn_pdrop
        self.resid_dropout = nn.Dropout(config.resid_pdrop)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        # (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # SDPA will not accept is_causal=True together with an explicit mask, so when
        # there is padding to mask we build one combined bias: the causal triangle
        # AND the padding columns, both set to -inf. Getting this wrong silently
        # leaks future tokens, which shows up as an implausibly low training loss.
        attn_bias = None
        if attention_mask is not None:
            neg_inf = torch.finfo(q.dtype).min
            causal = torch.ones(T, T, dtype=torch.bool, device=q.device).tril_()
            blocked = ~causal[None, None, :, :]  # (1, 1, T, T)
            blocked = blocked | (attention_mask[:, None, None, :] == 0)  # + padding
            attn_bias = torch.zeros(B, 1, T, T, dtype=q.dtype, device=q.device)
            attn_bias = attn_bias.masked_fill(blocked, neg_inf)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.attn_dropout_p if self.training else 0.0,
            is_causal=attn_bias is None,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class Block(nn.Module):
    """Pre-LN transformer block: x + attn(ln1(x)), then x + mlp(ln2(x))."""

    def __init__(self, config: MinGPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.resid_pdrop),
        )

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), attention_mask)
        x = x + self.mlp(self.ln_2(x))
        return x


class MinGPTForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MinGPTConfig
    base_model_prefix = "transformer"
    supports_gradient_checkpointing = False
    _supports_cache_class = False

    def __init__(self, config: MinGPTConfig):
        super().__init__(config)
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.embd_pdrop),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        # minGPT's scaled init for residual projections, applied by parameter name so
        # it catches both the attention output projection and the MLP's second Linear.
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def get_input_embeddings(self) -> nn.Module:
        return self.transformer["wte"]

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.transformer["wte"] = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, value: nn.Module) -> None:
        self.lm_head = value

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        **kwargs,
    ) -> CausalLMOutput:
        # Keep only the most recent block_size tokens. minGPT asserts here; cropping
        # instead is what makes an over-long prompt degrade gracefully rather than
        # crash (see the context-window test).
        if input_ids.size(1) > self.config.block_size:
            input_ids = input_ids[:, -self.config.block_size :]
            if attention_mask is not None:
                attention_mask = attention_mask[:, -self.config.block_size :]
            if labels is not None:
                labels = labels[:, -self.config.block_size :]

        B, T = input_ids.size()
        pos = torch.arange(T, dtype=torch.long, device=input_ids.device)

        x = self.transformer["drop"](
            self.transformer["wte"](input_ids) + self.transformer["wpe"](pos)
        )
        for block in self.transformer["h"]:
            x = block(x, attention_mask)
        x = self.transformer["ln_f"](x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            # Standard causal shift: token t predicts token t+1.
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )

        return CausalLMOutput(loss=loss, logits=logits)

    def prepare_inputs_for_generation(
        self, input_ids: torch.LongTensor, attention_mask=None, **kwargs
    ) -> dict:
        # No KV cache: at this scale a full forward per step is cheap, and skipping
        # the cache removes a whole class of subtle correctness bugs.
        if input_ids.size(1) > self.config.block_size:
            input_ids = input_ids[:, -self.config.block_size :]
            if attention_mask is not None:
                attention_mask = attention_mask[:, -self.config.block_size :]
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def num_parameters(self, only_trainable: bool = False, exclude_embeddings: bool = False) -> int:
        params = (p for p in self.parameters() if p.requires_grad or not only_trainable)
        if exclude_embeddings:
            embed_ids = {
                id(self.transformer["wte"].weight),
                id(self.transformer["wpe"].weight),
            }
            params = (p for p in params if id(p) not in embed_ids)
        return sum(p.numel() for p in params)


def register_architecture() -> None:
    """Teach ``AutoModelForCausalLM`` about this architecture.

    Registration lives here, in the module that defines the model, so that merely
    importing it is enough for ``from_pretrained`` to resolve a ``model_type:
    mingpt`` checkpoint. Keeping it in a separate builder module made loading work
    only for callers that happened to import that module first -- which is a bug that
    surfaces as a confusing "Transformers does not recognize this architecture".
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    if MinGPTConfig.model_type not in CONFIG_MAPPING_NAMES:
        try:
            AutoConfig.register(MinGPTConfig.model_type, MinGPTConfig)
            AutoModelForCausalLM.register(MinGPTConfig, MinGPTForCausalLM)
        except ValueError:
            # Already registered (e.g. module reimported under a different path).
            pass


register_architecture()
