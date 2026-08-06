# A Small Instruction-Following Language Model

A text-to-text model trained on [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k):
given an instruction (and optionally a context passage), it produces a response.

Three models were trained and compared:

| Run | Approach | Params (trainable) | Val loss | Val perplexity | Instruction-following |
|---|---|---:|---:|---:|---:|
| **`finetune`** (primary) | Full fine-tune of `distilgpt2` | 81.9M (100%) | **2.688** | **14.70** | **79.3%** |
| `lora` (stretch) | LoRA r=16 on `distilgpt2` | 82.7M (0.98%) | 2.714 | 15.08 | 75.9% |
| `scratch` (appendix) | minGPT `gpt-mini`, random init | 22.1M (100%) | 5.820 | 336.96 | 65.5% |
| _control_ | `distilgpt2`, no fine-tuning | — | — | — | 58.6% |

![training curves](reports/training_curve.png)

Test suite: **146 tests, all passing, ~24 s** (`pytest tests/`).

All five required components are complete, plus **all five stretch goals** —
[LoRA comparison](#1-lora-vs-full-fine-tuning), [quantisation](#2-post-training-quantisation),
[RAG](#3-rag-layer), [instruction-following eval](#4-automated-instruction-following-eval),
and a [Gradio UI](#5-gradio-demo-ui).

> **On output quality:** this is a small model trained for minutes. It reliably learns
> the *format* of an instruction response and is decent at tasks where the answer can
> be copied out of a provided passage. It is **not** factually reliable. The
> [Error analysis](#error-analysis) section quantifies exactly where and why it fails,
> rather than showing only the prompts that happened to work.

---

## Setup

Requires Python 3.10–3.13 (3.12 recommended; PyTorch has no 3.14 wheels yet).

```bash
python -m venv .venv && source .venv/bin/activate

# torch first, from the CUDA index matching your GPU.
# cu128 is required for Blackwell / sm_120 cards; the default PyPI wheel has no
# sm_120 kernels and will fail or silently fall back to CPU.
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0

pip install -r requirements.txt
```

CPU-only or a different CUDA version: install the matching `torch` build first; the
rest of `requirements.txt` is unchanged. Everything below runs on CPU, just slower.

Verify:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
pytest tests/
```

## Pre-trained checkpoints

Trained weights are **not in this repo** — `artifacts/finetune/final/model.safetensors`
alone is 327 MB, past GitHub's 100 MB per-file limit. They are mirrored here instead:

**[→ Checkpoints on Google Drive](https://drive.google.com/drive/folders/1GHbPpIIQo9xMWcTtFC9ZY5h26ETqwIct?usp=drive_link)**

Download the `artifacts/` folder from there into the repo root, so the layout matches
what the commands below expect:

```
artifacts/finetune/final    primary model -- full fine-tune of distilgpt2
artifacts/lora/final        LoRA r=16 adapter
artifacts/scratch/final     from-scratch minGPT
```

You do not need them to reproduce the results — training the primary model takes about
three minutes on one GPU, and the seed and library versions are pinned, so
`python -m src.train` regenerates the checkpoint the numbers in this README came from.

## Quickstart

```bash
# Train the primary model (~3 min on one GPU)
python -m src.train

# Train the from-scratch comparison (~3 min)
python -m src.train --option A --scratch-size gpt-mini

# Generate from a checkpoint
python -m src.generate \
    --checkpoint artifacts/finetune/final \
    --instruction "Explain why the sky appears blue." \
    --temperature 0.8 --max-new-tokens 128

# Full evaluation: perplexity, per-category breakdown, held-out generations
python -m src.evaluation.run_eval --checkpoint artifacts/finetune/final --run-name finetune

# Training curves
python -m src.evaluation.plot_curve --runs finetune scratch

# Tests
pytest tests/
```

Stretch goals:

```bash
# LoRA fine-tune (~3 min), then compare against the full fine-tune above
python -m src.train --option B --use-lora

# Automated instruction-following eval -- 15 prompt/rubric pairs
python -m src.evaluation.instruction_eval --checkpoint artifacts/finetune/final --run-name finetune

# RAG: no-context vs BM25-retrieved vs oracle-context perplexity
python -m src.rag.evaluate_rag --checkpoint artifacts/finetune/final

# Post-training quantisation size-vs-quality (needs bitsandbytes + CUDA)
python -m src.evaluation.quantize_eval --checkpoint artifacts/finetune/final

# Interactive demo UI
python -m src.app
```

Every training knob has a CLI flag; run `python -m src.train --help`. All defaults
live in the `TrainConfig` block at the top of [`src/train.py`](src/train.py).

## Demoing this model

What it can and cannot do follows directly from the [per-category
results](#perplexity-by-task-category-finetune-validation): **supply the information
and ask the model to manipulate it; do not ask it to recall facts.**

| Ask for | Val perplexity | Verdict |
|---|---:|---|
| Extraction / classification / summarisation from a passage you provide | 5–7 | Usable |
| A question answered *from a passage you provide* | 7.01 | Usable |
| A question from the model's own knowledge | 21–27 | Hallucinates |

**Use `--greedy` (i.e. `do_sample=False`) for factual demos.** Sampling at
`temperature=0.7` invents details; greedy decoding copies from the passage far more
faithfully. Same checkpoint, same prompts:

| Prompt | Sampled (T=0.7) | Greedy |
|---|---|---|
| "In what year was the company founded?" (passage says 1947) | — | ✅ "founded in 1947 by two engineers in a garage" |
| "What is the capital of Australia?" (passage says Canberra) | ✅ "The capital was Canberra" | ✅ "The capital of Australian is Canberra" |
| "Summarise this" (library funding passage) | ❌ invented "$100 million in revenue" and "a tax increase" | ⚠️ mostly right, invented "$1 million" |

Turn temperature *up* only for `creative_writing` and `brainstorming`, where invention
is the point and there is no fact to get wrong.

Two failure modes to expect in a live demo, both documented in the [error
analysis](#error-analysis): explicit output constraints are ignored ("Answer in one
word" produces a sentence), and extraction over-generates (asked for three colours
from a passage, it returned "Red - yellow"). Showing these deliberately is stronger
than hoping a reviewer misses them.

## Repository layout

```
src/
  data/
    load.py        HF loading + schema normalisation
    format.py      prompt/completion templating
    build.py       dedupe -> filter -> split -> tokenise, and the collator
  model/
    mingpt.py      minGPT architecture wrapped in HF interfaces (Option A)
    build.py       model + tokeniser construction, LoRA wrapping
  evaluation/
    metrics.py          token-weighted loss/perplexity, per-category breakdown
    prompts.py          held-out eval prompts + degeneration heuristics
    run_eval.py         evaluation entry point
    plot_curve.py       training-curve rendering
    instruction_eval.py 15 prompt/rubric pairs, programmatically scored
    quantize_eval.py    INT8/INT4 size-vs-quality comparison
  rag/
    retriever.py        BM25, implemented from scratch (no dependencies)
    evaluate_rag.py     no-context vs retrieved vs oracle comparison
  app.py           Gradio demo UI
  train.py         training entry point (config block at top)
  generate.py      inference entry point
tests/             the 10 required scenarios (99 tests)
artifacts/         checkpoints (gitignored -- see Pre-trained checkpoints above)
reports/           metrics, eval reports, curves
```

---

## Choices, and why

### Why Option B (fine-tune) as the primary model

**I chose fine-tuning because the deliverable is a model that demonstrably works, and
13 MB of text is nowhere near enough to teach English from scratch.** `distilgpt2`
already knows grammar and word meaning, so the entire training budget goes into
learning the instruction format rather than relearning the language — which is why it
reaches validation perplexity 14.70 in three minutes, while an equivalently-trained
from-scratch model sits at 336.96. I built the from-scratch model as well, because
the comparison is the most honest way to justify the choice: the numbers below are
the argument, not my assertion.

### Why Dolly-15k

Single-turn, so the pipeline is a straightforward prompt→completion map with no
conversation-flattening decisions to defend. It is permissively licensed (CC BY-SA
3.0, commercial use permitted), unlike Alpaca's non-commercial CC BY-NC 4.0. At 15k
rows it is large enough to show a real training curve inside the time box. Its eight
task categories also give a free evaluation axis — see the per-category breakdown,
which turned out to be the most informative result in this project.

### Architecture

**Option B:** `distilgpt2` — 6 layers, 768 hidden, 12 heads, 1024 context, 82M
parameters. Full fine-tuning rather than LoRA: at this size the whole model fits
comfortably in memory and full fine-tuning is the stronger baseline. LoRA is
implemented and wired up (`--use-lora`, rank 16, alpha 32, targeting `c_attn` and
`c_proj`) but the head-to-head comparison is left as future work.

**Option A:** minGPT at `gpt-mini` scale — 6 layers, 192 hidden, 6 heads, 512
context, **22.1M parameters**, comfortably under the 50M ceiling (`gpt-micro` is also
available at 13.7M). This is Karpathy's architecture — pre-LayerNorm blocks, learned
position embeddings, 4× GELU MLP, untied LM head, and minGPT's initialisation
including the `1/sqrt(2·n_layer)` residual scaling.

Rather than write a second training loop for it, `MinGPTForCausalLM` subclasses
`PreTrainedModel` and `GenerationMixin`. Both models therefore go through *identical*
training, inference and test code, so the comparison measures the models rather than
two different harnesses.

---

## Data pipeline

Dolly rows are `{instruction, context, response, category}`, normalised into:

```
### Instruction:
{instruction}

### Input:              <- omitted entirely when context is empty
{context}

### Response:
{response}<|endoftext|>
```

An empty `### Input:` block is *omitted rather than left blank*, so the model never
learns that a blank input section is normal.

### Ordering, and why it matters

**dedupe → filter → split → tokenise.** Deduplicating *before* splitting is the step
that makes the no-leakage guarantee real: Dolly contains 203 rows whose
instruction+context duplicate an earlier row, and had the split come first, the same
question could land on both sides — validation loss would be quietly optimistic while
a naive leakage test still passed. The duplicate check hashes the normalised
(lowercased, whitespace-collapsed) instruction+context; the response is deliberately
excluded, since two rows asking an identical question with different answers are
still leakage.

### Filtering decisions

| Decision | Rows | Rationale |
|---|---:|---|
| Raw dataset | 15,011 | |
| Dropped: empty instruction | 0 | Would be an unanswerable example |
| Dropped: empty response | 0 | Nothing to supervise |
| Dropped: duplicate instruction+context | 203 | Prevents cross-split leakage |
| Dropped: prompt alone ≥ 512 tokens | 478 | After truncation these carry **zero** response tokens, producing a NaN loss |
| **Kept** | **14,330** | |
| → train | 13,608 | |
| → validation | 722 | 5%, fixed seed 42 |
| Truncated (completion trimmed from the right) | 403 | Long responses; prompt always preserved intact |

Verified: **fingerprint overlap between train and validation is exactly 0.**

The 478 dropped rows are a direct consequence of the 512-token window; raising
`--max-length` to 1024 (which `distilgpt2` supports) recovers most of them at roughly
double the compute. 512 was kept so that Option A and Option B see the same data.

### Two decisions worth calling out

**Loss is computed on the response only.** Prompt tokens get label `-100`. The
alternative — training on the whole sequence — spends capacity teaching an 82M model
to reproduce question text that it is always *given* at inference time. This also
means every perplexity number in this README describes response prediction, which is
the thing the model is actually for.

**Padding is per-batch, not to `max_length`.** Padding every row to 512 would spend
most of each batch on padding, since Dolly's median example is far shorter. Labels
are padded with `-100` rather than the pad id — an important distinction here,
because `pad_token` is aliased to `eos_token` for GPT-2, so padding labels with the
raw id would mask out the genuine end-of-sequence token and the model would never
learn to stop.

---

## Results

### Quantitative

| Metric | `finetune` | `scratch` |
|---|---:|---:|
| Final train loss | 2.797 | 5.618 |
| Final validation loss | 2.688 | 5.820 |
| Validation perplexity | **14.70** | 336.96 |
| Val perplexity (token-weighted, `run_eval`) | 15.58 | 345.84 |
| Parameters | 81.9M | 22.1M |
| Training wall-clock (1× RTX PRO 6000) | 164 s (2,553 steps) | 185 s (6,808 steps) |

The two perplexity rows differ because `Trainer` averages per-batch means while
`src/evaluation/metrics.py` sums cross-entropy over every supervised token and divides
once at the end. The token-weighted figure is the more correct of the two; with
dynamic padding, batches vary enough in length that batch-averaging over-weights short
examples. Both are reported rather than silently picking the flattering one.

### Perplexity by task category (`finetune`, validation)

This is the most informative result in the project:

| Category | Perplexity | Response tokens |
|---|---:|---:|
| information_extraction | **4.95** | 3,300 |
| classification | **5.40** | 3,979 |
| summarization | **6.88** | 6,501 |
| closed_qa | **7.01** | 2,807 |
| open_qa | 21.44 | 12,078 |
| general_qa | 22.44 | 13,388 |
| brainstorming | 23.71 | 7,266 |
| creative_writing | **26.79** | 6,957 |

There is a clean 3–5× split, and it falls exactly along one line: **whether the answer
is present in the prompt.** The four cheap categories all supply a context passage the
answer can be lifted from. The four expensive ones require generating content from
parameters. The model has learned to copy and reformat; it has not learned to recall.

### Qualitative — held-out prompts

Full outputs for all 8 prompts: [`reports/finetune_eval.md`](reports/finetune_eval.md)
and [`reports/scratch_eval.md`](reports/scratch_eval.md). Representative samples:

**closed_qa** (answer available in context) — *correct*:
> **Q:** Based on the passage, how tall is the tower and when was it completed?
> **A:** It was completed 8 September 1889.

Right year, right shape — but note it invented a day and month, and dropped the
height entirely despite it being in the passage.

**information_extraction** — *format right, content hallucinated*:
> **Q:** Extract the names of the planets mentioned in this passage as a comma-separated list.
> **A:** Mercury (Latin for "star-shaped planet"), Venus(1), Neptune are all planets with…

Correct output shape. But "Latin for star-shaped planet" is invented, and Neptune is
not in the passage while Earth, Mars, Jupiter and Saturn are.

**classification** — *task not actually performed*:
> **Q:** Classify each of the following as either a fruit or a vegetable: carrot, apple, spinach, banana, potato.
> **A:** Peel (or banana) is a plant that grows in arid climates and has a large range of…

It produces fluent text on the right topic and never performs the classification.

**brainstorming** — *format learned perfectly, content unusable*. Output of the exact
`src.generate` command in the Quickstart above (`--seed 7`):
> **Q:** Give three tips for learning to cook.
> **A:** 1) Take a knife or spatula and stick it together with a fork, using a hand and elbow.
> 2) Set the stove on the stovetop and cook until both sides are fully cooked.
> 3) Let it cool before you leave to rest.

Exactly three numbered tips, each a well-formed imperative sentence on the right
topic — and not one of them is usable advice. This single example captures the
model's overall character better than any aggregate metric: **the format is solved,
the content is not.**

**Scratch model**, same prompts — the format is learned, the content is not:
> **classification →** `Wood: eggs, cat, cheese, blue`
> **information_extraction →** `South Africa • Europe Black Jordan`
> **brainstorming →** `1. you need a night- You should be easy to know how you are a few of your favor`

Numbered lists for brainstorming, bullets for extraction, `label: items` for
classification. At 22M parameters and 13 MB of text, the model learned the *shape* of
each task type and essentially nothing about meaning.

### Error analysis

Where the model fails, and why:

1. **Factual recall is unreliable — the dominant failure.** Confident, fluent, wrong.
   82M parameters is not enough capacity to store much world knowledge, and three
   epochs over 13 MB adds almost none. This is the direct cause of the 3–5× perplexity
   gap between grounded and open-ended categories.

2. **Instructions with explicit structure are not followed.** "Classify each of the
   following" produced prose, not a classification. The model learned the *register*
   of an instruction response far more strongly than the constraint inside it.
   Instruction-following is a capability that emerges with scale and with
   preference-tuning, and neither is present here.

3. **Extraction over-generates.** Asked for names in a passage, it emits some correct
   ones, some absent ones, and unrequested commentary. Copying is only partially
   learned — there is no mechanism enforcing that output be grounded in the input.

4. **Long-range coherence degrades past roughly 40–60 tokens.** Early sentences are
   usually on-topic; later ones drift. Repetition is measurably suppressed by the
   `repetition_penalty=1.1` default: across the 8 eval prompts × 6 seeds, the mean
   repeated-4-gram ratio is 0.079 at penalty 1.0 versus 0.003 at 1.1 — a 26× increase
   in repetition without it. Notably, neither setting tripped the degeneracy
   threshold (0/48 flagged in both cases), so the penalty is tightening output that
   was already non-collapsed rather than rescuing a broken model.

5. **Arithmetic is absent.** Not tested in the eval set because there is no realistic
   prospect of it working at this scale.

6. **The from-scratch model overfits visibly.** Its training loss falls to ~4.9 while
   validation flattens at 5.82 (clear in the right-hand curve above) — 13 MB is simply
   too little data for a 22M-parameter model trained for 8 epochs. More epochs would
   widen the gap, not close it.

**What did work:** the training loop is correct (the overfit test drives loss from
10.85 to <0.1 on 12 examples), the pipeline has no leakage, the format is learned
reliably, and grounded tasks reach single-digit perplexity — genuinely reasonable for
this size.

---

# Stretch goals

All five were completed. The RAG result is the most interesting, because it
independently confirms the per-category finding above.

## 1. LoRA vs full fine-tuning

Same base model, same data, same 3 epochs and batch size. LoRA rank 16, alpha 32,
dropout 0.05, targeting `c_attn` and `c_proj` — GPT-2 fuses Q/K/V into a single
`c_attn`, so those two modules cover the whole attention block, which is where
instruction-following behaviour is learned.

| | Full fine-tune | LoRA r=16 |
|---|---:|---:|
| Trainable parameters | 81,912,576 (100%) | **811,008 (0.98%)** |
| Final train loss | 2.797 | 2.924 |
| Final validation loss | **2.688** | 2.714 |
| Validation perplexity | **14.70** | 15.08 (**+2.6%**) |
| Instruction-following score | **79.3%** | 75.9% |
| Training wall-clock | 164 s | 173 s |

**LoRA reaches within 2.6% of full fine-tuning perplexity while training 1% of the
weights.** The learning rate differs (3e-4 for LoRA vs 5e-5 for full) — adapters both
tolerate and require a higher rate, so holding it fixed would have handicapped LoRA
rather than made the comparison fairer.

The honest caveat: at 82M parameters LoRA solves a problem this project does not
have. Full fine-tuning fits in memory easily and is 9 seconds *faster* here, because
the adapter's extra matrix multiplications cost more than the saved optimiser state
at this scale. LoRA's advantages — memory, cheap multi-task adapter swapping — appear
at 7B, not 82M. What this result establishes is that the technique is correctly
implemented and costs very little quality, which is what would transfer.

## 2. Post-training quantisation

bitsandbytes, evaluated on the same validation split as everything else:

| Precision | Memory | vs bf16 | Val perplexity | Quality cost |
|---|---:|---:|---:|---:|
| bf16 (baseline) | 156.2 MB | — | 15.60 | — |
| **INT8** (LLM.int8()) | 115.7 MB | **−25.9%** | 15.64 | **+0.25%** |
| INT4 (NF4, double-quant) | 95.5 MB | **−38.9%** | 16.24 | +4.07% |

**INT8 is essentially free** — a quarter of the memory for a quarter of a percent of
perplexity. INT4 costs 4% quality for 39% memory, which is a reasonable trade when
memory is the binding constraint.

The interesting detail is *why* the savings cap at 39% rather than approaching 75%:
bitsandbytes quantises `nn.Linear` layers only, and `distilgpt2`'s embedding table is
39.4M of its 81.9M parameters (48%). Nearly half the model is untouched by
quantisation. This is a small-model artefact — in a 7B model the embeddings are a few
percent of parameters and INT4 approaches its theoretical saving.

> Getting this measurement right required care. My first run reported INT8 as *larger*
> than bf16, because the quantised loads left the unquantised modules at the default
> fp32 while the baseline was bf16 — it was measuring the default dtype, not the
> quantisation. Passing `dtype=torch.bfloat16` to every load fixed it.

## 3. RAG layer

The per-category evaluation found a 3–5× perplexity gap between tasks whose answer
sits in a provided passage and tasks needing recall from parameters. If that reading
is right, *supplying* a passage should move an answer from the expensive regime into
the cheap one. This tests it directly.

BM25 is implemented from scratch in [`src/rag/retriever.py`](src/rag/retriever.py) —
about 60 lines, no dependencies. The corpus is 3,965 unique context passages from
Dolly. 200 validation examples that have a gold passage are evaluated with it
stripped away, under three conditions:

| Condition | Loss | Perplexity | vs no-context |
|---|---:|---:|---:|
| No context (recall from parameters) | 3.2486 | 25.75 | — |
| BM25-retrieved context | 2.6396 | **14.01** | **−45.6%** |
| Gold context (oracle upper bound) | 1.9696 | **7.17** | **−72.2%** |

Retrieval quality: **recall@3 = 87.5%**, recall@1 = 76.0%.

Two things stand out. **Retrieval nearly halves perplexity** (25.75 → 14.01),
capturing about 63% of the headroom the oracle defines. And the oracle number, 7.17,
lands almost exactly on the independently-measured `closed_qa` perplexity of **7.01**
from the per-category table — two different experiments agreeing that supplying the
passage converts an open_qa problem into a closed_qa problem. That is the strongest
single piece of evidence in this project, and it is why RAG is the fix I would reach
for first, ahead of more training.

The `oracle` condition matters methodologically: without it, the gain from
`retrieved` could not be distinguished from the model simply preferring longer
prompts, and the headroom left for a better retriever would be invisible.

**Honest limits.** Lower perplexity on the gold response is not the same as a correct
answer. Asked "How tall is the Eiffel Tower?" with the correct passage retrieved
(score 22.7), the model still replied *"It is the tallest building in Europe"* — it
found the right document and failed to extract the number. Retrieval fixes the
*availability* of the fact; extracting it reliably is a model-capability problem that
82M parameters do not solve. BM25 is also purely lexical: a question about "the French
capital" will not retrieve a passage that only says "Paris". Embedding retrieval is
the fix.

## 4. Automated instruction-following eval

15 prompt/rubric pairs in [`src/evaluation/instruction_eval.py`](src/evaluation/instruction_eval.py),
58 checks total. Each rubric asserts mechanically-verifiable properties — "produced at
least three numbered items", "mentioned Canberra", "did not echo the instruction back"
— so a model gets partial credit for right format with wrong content, which is exactly
this model's failure mode.

| Model | Score | Checks | Prompts perfect |
|---|---:|---:|---:|
| `finetune` | **79.3%** | 46/58 | 6/15 |
| `lora` | 75.9% | 44/58 | 3/15 |
| `scratch` (minGPT 22M) | 65.5% | 38/58 | 0/15 |
| `distilgpt2`, no fine-tuning (control) | 58.6% | 34/58 | 0/15 |

**Fine-tuning adds +20.7 points over the untuned base**, which is the number that
shows the training did something an easier explanation cannot account for.

The control also exposes something perplexity hides: the from-scratch minGPT scores
**higher on instruction-following (65.5%) than untuned `distilgpt2` (58.6%)**, despite
having 23× worse perplexity. It learned the Dolly response format, while base
`distilgpt2` just continues text. Format adherence and language quality are separate
axes, and only one of them shows up in perplexity.

**Why not LLM-as-judge:** it needs an API key, costs money per run, and is itself
non-deterministic — a poor fit for something meant to be reproducible and CI-runnable.
The trade-off is real and worth stating: these rubrics check shallow, verifiable
properties, not genuine answer quality. A model could pass `mentions_canberra` inside
an otherwise nonsensical sentence. The 58.6% floor for an untuned model reflects this
— generic checks like `non_degenerate` are easy to pass. The metric is meaningful as a
*relative* comparison between models, not as an absolute quality score.

## 5. Gradio demo UI

```bash
python -m src.app                 # http://127.0.0.1:7860
python -m src.app --share         # public link
```

Model selector across all trained checkpoints (lazily loaded and cached), every
decoding parameter as a live control, a BM25 retrieval toggle so the RAG difference is
visible side-by-side, and a collapsible panel showing the exact prompt sent to the
model — which makes the prompt template and the retrieved passages inspectable rather
than hidden. The header states plainly that the model is not factually reliable.

---

## Test suite

```bash
pytest tests/          # 99 tests, ~15 s
```

All ten required scenarios:

| # | Scenario | File | Notes |
|---|---|---|---|
| 1 | Tokenizer round-trip | `test_tokenizer.py` | Toy strings, real dataset rows, and the prompt template; byte-level BPE should be lossless even for emoji |
| 2 | Shapes, split sizes sum, no leakage | `test_data_pipeline.py` | Leakage checked on **content fingerprints**, not indices; plus a dataset that is 50% duplicates |
| 3 | Overfit sanity check | `test_training_loop.py` | 12 examples, 900 steps: loss 10.85 → <0.1. Also asserts initial loss ≈ ln(vocab) and that every parameter receives gradient |
| 4 | Generation is non-empty, not one repeated token | `test_generation.py` | 4 prompts; also asserts different prompts give different outputs |
| 5 | Empty prompt does not raise | `test_generation.py` | Plus whitespace-only variants |
| 6 | Over-long prompt truncated gracefully | `test_generation.py` | Also asserts truncation keeps the **tail**, preserving the response header |
| 7 | `max_new_tokens` 0 and very large | `test_generation.py` | 0 and negatives return `""`; huge values capped by both an explicit ceiling and the context window |
| 8 | Greedy determinism | `test_determinism.py` | Byte-identical; still holds with a sampling call in between |
| 9 | Seeded sampling | `test_determinism.py` | Same seed → identical, different seeds → different; fails in both directions if seeding is wrong |
| 10 | Quality gate on 8 fixed prompts | `test_quality_gate.py` | Shares its prompts and heuristics with the eval report, so they cannot drift |

Plus coverage for the stretch-goal components:

| File | Covers |
|---|---|
| `test_rag.py` | BM25 tokenisation, ranking, top-k, determinism, empty/no-match queries, context-budget handling |
| `test_instruction_eval.py` | Every rubric primitive against inputs that should pass *and* fail; that no rubric consists only of generic checks; scoring determinism |
| `test_checkpoint_loading.py` | Regression tests for the two loading bugs below — minGPT self-registration (in a clean subprocess) and LoRA adapter reassembly |

Two design decisions:

**`pytest tests/` works without training first.** Tests needing a *trained* model
resolve one in order: `$SLM_CHECKPOINT` → `artifacts/finetune/final` → the pretrained
base model. A fresh clone still runs all ten scenarios for real rather than skipping
them.

**The quality gate is a regression gate, not a quality judgement.** Its thresholds
(repeated 4-gram ratio, distinct-token ratio) are deliberately loose — they catch a
model that has *collapsed*, which is what a gate should do. Asserting that a
three-minute 82M model writes good prose would produce a test that fails for the wrong
reason. `test_degeneracy_heuristics_flag_known_bad_output` verifies the gate is capable
of failing.

**Four real bugs were caught by writing tests and building on top of this code:**

1. The splitter crashed on single-row datasets (`select(range(1, 1))` on a 1-row
   dataset raises).
2. **minGPT attention leaked future tokens whenever a padding mask was present.**
   `is_causal` cannot be combined with an explicit mask in
   `scaled_dot_product_attention`, so the causal triangle had to be folded into the
   bias. This is the dangerous kind of bug — it shows up as an implausibly *good* loss.
3. **The minGPT architecture registration lived in the wrong module.** It sat in
   `model/build.py`, so loading a from-scratch checkpoint only worked for callers who
   happened to import that module first. Writing the instruction eval — which imports
   `src.generate` directly — surfaced it immediately. Registration now happens on
   import of the module that defines the model.
4. **The quantisation measurement was wrong** in a way that reversed its conclusion
   (INT8 appeared *larger* than bf16); see the quantisation section.

---

## Known limitations

- **Not factually reliable.** See the error analysis. Do not use output as information.
- **English only**, and inherits Dolly's biases — it is Databricks-employee-written,
  skewed towards Wikipedia-style topics and Western general knowledge.
- **No safety tuning whatsoever.** No RLHF, no preference tuning, no refusal
  behaviour, no content filtering. It will attempt any prompt.
- **512-token context** as trained, which drops 478 long examples.
- **No KV cache in the minGPT model** — generation recomputes the full forward pass
  per step. Fine at 22M parameters; would matter at scale.
- **Single-GPU only.** The training script does not use distributed training.
- **Retrieval is lexical only.** BM25 cannot match paraphrases or synonyms, and the
  RAG evaluation uses a corpus known to contain the answer — the optimistic case.
- **The instruction-following eval checks shallow properties**, not answer quality;
  it is meaningful as a relative comparison, not an absolute score.
- **Quantisation savings are capped at ~39%** because the embedding table is 48% of
  parameters and is not quantised.
- **GPU 0 on the development machine drives the display** and its watchdog kills long
  kernels (`cudaErrorLaunchTimeout`); runs were pinned to GPU 1 via
  `CUDA_VISIBLE_DEVICES=1`. Worth knowing if reproducing on a workstation.

---

## What I would do differently with 10× the time or compute

**Start from a bigger, better base.** The single highest-leverage change is not more
training — it is a stronger starting point. `SmolLM2-360M` or `Qwen2.5-0.5B` are
trained on trillions of tokens rather than `distilgpt2`'s WebText, and both are
strong instruction-followers before any fine-tuning. Nearly every failure in the error
analysis above is a capacity-and-pretraining problem, and none of them are fixable by
running more epochs over the same 13 MB. I would expect the structured-instruction
failures (the classification case) to largely disappear.

**Fix the data before touching the model.** Dolly's 15k rows are human-written but
uneven — some responses are one word, some are essays, some contain Wikipedia markup
artefacts. With more time I would: filter on response quality rather than just
non-emptiness; deduplicate semantically (embedding similarity) rather than by exact
hash, since near-duplicate paraphrases are still leakage my current fingerprint
misses; blend in a second permissively-licensed instruction set to reduce
single-source bias; and stratify the train/val split by category so the 722-row
validation set has stable per-category estimates (creative_writing currently has few
enough tokens that its perplexity is noisy).

**Deepen the evaluation past shallow checks.** The instruction-following eval built
here scores verifiable properties, which keeps it deterministic and free but means it
cannot tell a well-formed correct answer from a well-formed wrong one. I would add an
LLM-as-judge rubric over 200+ prompts scoring helpfulness and factual grounding
(accepting the cost and non-determinism as the price of measuring what matters); a
held-out set with *known* answers to measure hallucination rate directly rather than
describing it qualitatively; exact-match scoring for the classification and extraction
categories, where it is possible and far more meaningful than perplexity; and
per-category confidence intervals via bootstrap resampling — `creative_writing`
currently has few enough tokens that its perplexity is noisy.

**Run the experiments the current setup only gestures at.** A learning-rate and
batch-size sweep, since the current values are reasonable defaults rather than tuned
ones. An ablation on prompt-masking, which I argued for on principle but did not
measure. A LoRA rank sweep — r=16 was chosen conventionally, and the 2.6% gap to full
fine-tuning may close at r=32 or 64. A scaling study across
`gpt-micro`/`gpt-mini`/`distilgpt2`/`SmolLM2` at fixed data, to plot the actual
capacity curve — that would turn "the model is too small" from an assertion into a
measurement.

**Make retrieval carry more of the load.** The RAG result above is the clearest signal
in this project: retrieval closed 63% of the gap to the oracle, and the oracle itself
cut perplexity 72%. The obvious next steps are dense embedding retrieval to fix BM25's
inability to match paraphrases, a reranker over the top-20 candidates, and — most
importantly — fine-tuning the model *with* retrieved context in its training prompts,
so it learns to ground answers in provided passages rather than having context bolted
on at inference time. The Eiffel Tower failure (right passage retrieved, wrong answer
given) is precisely what that would target.

**Then production concerns.** Preference tuning (DPO is cheap and would sharply
improve format adherence — the structured-instruction failures are exactly what it
targets). A proper serving path with KV caching, batched inference and streaming.
Quantisation-aware training rather than the post-training quantisation measured above,
which would let INT4 recover most of its 4% quality cost. And the operational layer
this deliberately omits: request/response logging, a regression suite run against every
new checkpoint, and a rollback path — the quality gate in `tests/` is the seed of that,
but a real deployment needs the gate wired into CI with per-category thresholds rather
than run by hand.
