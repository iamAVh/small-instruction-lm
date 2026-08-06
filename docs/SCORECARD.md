# Model Scorecard & Prompting Guide

Every number here is reproduced from the JSON files in [`reports/`](../reports/), not
retyped by hand. Regenerate them with the commands in each section.

- [Part 1 — Scores](#part-1--scores)
- [Part 2 — How each metric is calculated](#part-2--how-each-metric-is-calculated)
- [Part 3 — Prompting guide](#part-3--prompting-guide)

---

# Part 1 — Scores

## Headline comparison

| Model | Params (trainable) | Val loss | Val perplexity | Instruction-following |
|---|---:|---:|---:|---:|
| **`finetune`** — full fine-tune of distilgpt2 | 81.9M (100%) | **2.688** | **14.70** | **79.3%** |
| `lora` — LoRA r=16 on distilgpt2 | 82.7M (0.98%) | 2.714 | 15.08 | 75.9% |
| `scratch` — minGPT gpt-mini, random init | 22.1M (100%) | 5.820 | 336.96 | 65.5% |
| `distilgpt2` — no fine-tuning (control) | 81.9M (—) | — | — | 58.6% |

Training configuration (identical unless noted):

| | `finetune` | `lora` | `scratch` |
|---|---|---|---|
| Learning rate | 5e-5 | 3e-4 | 3e-4 |
| Epochs | 3 | 3 | 8 |
| Batch size | 16 | 16 | 16 |
| Max sequence length | 512 | 512 | 512 |
| Seed | 42 | 42 | 42 |
| Wall-clock | 164 s | 173 s | 185 s |

The learning rates differ deliberately. Adapters need a higher rate than full
fine-tuning, and a randomly-initialised model needs a far higher rate than a
pretrained one. Forcing one shared value would have handicapped two of the three runs
rather than making the comparison fairer.

## Perplexity by task category

Validation set, 722 examples, 56,276 scored response tokens.

| Category | `finetune` | `scratch` | Response tokens |
|---|---:|---:|---:|
| information_extraction | **4.95** | 473.58 | 3,300 |
| classification | **5.40** | 298.58 | 3,979 |
| summarization | **6.88** | 465.78 | 6,501 |
| closed_qa | **7.01** | 532.10 | 2,807 |
| open_qa | 21.44 | 304.64 | 12,078 |
| general_qa | 22.44 | 310.38 | 13,388 |
| brainstorming | 23.71 | **290.49** | 7,266 |
| creative_writing | 26.79 | 379.69 | 6,957 |
| **Overall** | **15.58** | **345.84** | 56,276 |

**Two findings live in this table.**

**1. For `finetune`, there is a clean 3–5× split**, and it falls on exactly one line:
whether the answer is present in the prompt. The four cheap categories all supply a
context passage the answer can be lifted from; the four expensive ones require
generating content from parameters. The model learned to copy and reformat, not to
recall.

**2. For `scratch`, the ordering is inverted.** Its *worst* category is `closed_qa`
(532) — the one that is `finetune`'s 4th best. Its best is `brainstorming` (290),
which is `finetune`'s 3rd worst. The grounded categories require actually reading a
long passage and pulling content out of it, and a 22M model trained on 13 MB never
learned to read. It only learned surface format, so it does relatively better on the
open-ended categories where any fluent-looking text is partially credited. Copying is
a *learned* capability, not a free one.

## Instruction-following scores

15 prompts × 58 checks total.

| Model | Score | Checks passed | Prompts perfect |
|---|---:|---:|---:|
| `finetune` | **79.3%** | 46/58 | 6/15 |
| `lora` | 75.9% | 44/58 | 3/15 |
| `scratch` | 65.5% | 38/58 | 0/15 |
| `distilgpt2` (control) | 58.6% | 34/58 | 0/15 |

By category (mean score across that category's prompts):

| Category | `finetune` | `lora` | `scratch` | `distilgpt2` |
|---|---:|---:|---:|---:|
| instruction_format | **100.0%** | 77.5% | 65.0% | 65.0% |
| brainstorming | **83.3%** | 70.8% | 70.8% | 58.3% |
| closed_qa | **83.3%** | 83.3% | 66.7% | 66.7% |
| summarization | 77.5% | **87.5%** | 65.0% | 57.5% |
| classification | 75.0% | 75.0% | 75.0% | 50.0% |
| creative_writing | 75.0% | **100.0%** | 50.0% | 50.0% |
| open_qa | **66.7%** | 54.2% | 54.2% | 70.8% |
| information_extraction | 62.5% | 62.5% | 62.5% | 50.0% |

**Fine-tuning adds +20.7 points over the untuned control.** That gap is the number
that shows training accomplished something a simpler explanation cannot account for.

Note `open_qa`, where the untuned control (70.8%) *beats* every fine-tuned model. The
open_qa rubrics reward substantive free-form text, which base distilgpt2 produces
happily because it simply continues writing. Fine-tuning teaches the model to answer
and then stop — better behaviour that this particular rubric does not reward. It is a
limitation of the metric, not evidence that fine-tuning hurt.

## Stretch-goal results

**RAG** — 200 validation examples, 3,965-passage corpus, BM25 top-3.
Retrieval: recall@3 = 87.5%, recall@1 = 76.0%.

| Condition | Loss | Perplexity | vs no-context |
|---|---:|---:|---:|
| No context (recall from parameters) | 3.2486 | 25.75 | — |
| BM25-retrieved context | 2.6396 | **14.01** | **−45.6%** |
| Gold context (oracle) | 1.9696 | **7.17** | **−72.2%** |

The oracle figure of **7.17** lands almost exactly on the independently-measured
`closed_qa` perplexity of **7.01** above. Two different experiments agreeing that
supplying the passage converts an open-QA problem into a closed-QA problem.

**Quantisation** — same validation split.

| Precision | Memory | vs bf16 | Val perplexity | Quality cost |
|---|---:|---:|---:|---:|
| bf16 | 156.2 MB | — | 15.60 | — |
| INT8 | 115.7 MB | **−25.9%** | 15.64 | **+0.25%** |
| INT4 (NF4) | 95.5 MB | **−38.9%** | 16.24 | +4.07% |

## Data the scores are computed over

| Stage | Rows |
|---|---:|
| Raw Dolly-15k | 15,011 |
| − duplicate instruction+context | 203 |
| − prompt alone ≥ 512 tokens | 478 |
| **Kept** | **14,330** |
| → train | 13,608 |
| → validation | 722 |

Train/validation fingerprint overlap: **0**.

---

# Part 2 — How each metric is calculated

## Metric 1 — Cross-entropy loss

The model outputs a probability distribution over all 50,257 vocabulary tokens at each
position. Loss is the average negative log-probability it assigned to the token that
actually came next:

```
loss = −(1/N) · Σ log P(correct token | all previous tokens)
```

- Perfect prediction (P = 1.0) → loss 0
- Random guessing over 50,257 tokens → loss ≈ ln(50257) ≈ **10.82**

A fresh random model starts at ~10.85, which is one of the assertions in
`tests/test_training_loop.py` — starting far from that value indicates a broken
initialisation or mislabelled data.

**Only response tokens count.** Prompt tokens carry label `-100` and are excluded.
Every loss and perplexity figure in this document therefore measures *how well the
model predicts responses*, not how well it reproduces questions it is always given.

## Metric 2 — Perplexity

```
perplexity = e^loss
```

Interpretable as "how many tokens the model was effectively choosing between." A
perplexity of 15 means the model was about as uncertain as if picking uniformly among
15 options. Lower is better; 1.0 is perfect.

| Loss | Perplexity | Meaning |
|---:|---:|---|
| 0.0 | 1.0 | Perfect |
| 2.0 | 7.4 | Good for this model size |
| 2.7 | 14.9 | Where `finetune` landed |
| 5.8 | 337 | Where `scratch` landed |
| 10.82 | 50,257 | Random |

**Token-weighted, not batch-averaged.** Cross-entropy is summed over every supervised
token and divided by the total token count once at the end:

```python
mean_loss = total_loss_summed / total_supervised_tokens
```

Averaging per-batch means instead would over-weight short examples, and with dynamic
padding the batches vary a lot in length. This is why two slightly different numbers
appear for the same model — `Trainer` reports batch-averaged (14.70) while
`src/evaluation/metrics.py` reports token-weighted (15.58). Both are published rather
than silently picking the flattering one; the token-weighted figure is the more
correct.

Implementation: [`src/evaluation/metrics.py`](../src/evaluation/metrics.py)

```bash
python -m src.evaluation.run_eval --checkpoint artifacts/finetune/final --run-name finetune
```

## Metric 3 — Per-category perplexity

The same computation, with each example's loss attributed to its Dolly category before
aggregating. Each category is token-weighted within itself. Category counts vary
(`open_qa` has 12,078 response tokens, `closed_qa` only 2,807), so the smaller
categories carry more sampling noise — `creative_writing` and `closed_qa` estimates
are the least stable.

## Metric 4 — Instruction-following score

**This is not perplexity.** Perplexity measures next-token prediction; a model can
improve on it while getting *worse* at doing what it was told. This metric measures the
second thing directly.

15 prompts, each with a rubric of independent pass/fail checks:

```
score = total checks passed / total checks across all prompts
```

Each prompt's rubric contains:
- **Task-specific checks** — e.g. `mentions_canberra`, `has_three_items`, `uses_commas`
- **Two generic checks** applied to every prompt — `non_degenerate` (not a repetition
  loop) and `does_not_echo_instruction` (output isn't largely a copy of the prompt)

That is 30 generic checks and 28 task-specific ones out of 58.

> **The most important caveat in this document.** Because just over half the checks
> are generic, any model producing fluent non-repetitive text scores well above zero.
> **58.6% is roughly the floor, not a midpoint.** This metric is meaningful as a
> *relative* comparison between models, never as an absolute quality score. A model
> could pass `mentions_canberra` inside an otherwise nonsensical sentence.

Checks are mechanical predicates, not judgements:

| Check | Passes when |
|---|---|
| `contains_any("canberra")` | The string appears (case-insensitive) |
| `min_list_items(3)` | ≥3 numbered, bulleted, or newline-separated items |
| `word_count_between(1, 25)` | Output length in range |
| `max_sentences(2)` | ≤2 sentences after splitting on `.!?` |
| `excludes("\n-")` | The substring is absent |
| `non_degenerate()` | Repeated-4-gram ratio ≤0.5 and distinct-token ratio ≥0.25 |
| `does_not_echo_instruction()` | <60% of output words also appear in the instruction |

**Why not LLM-as-judge:** it needs an API key, costs money per run, and is itself
non-deterministic — a poor fit for something meant to be reproducible and CI-runnable.
The trade-off is that these rubrics verify shallow properties rather than genuine
answer quality. That limit is real and is why the control model is included: it
calibrates where the floor sits.

The rubric primitives are themselves tested — `tests/test_instruction_eval.py` asserts
each one against inputs that should pass *and* inputs that should fail, and asserts
that no rubric consists only of generic checks.

Implementation: [`src/evaluation/instruction_eval.py`](../src/evaluation/instruction_eval.py)

```bash
python -m src.evaluation.instruction_eval --checkpoint artifacts/finetune/final --run-name finetune
```

## Metric 5 — Retrieval recall

```
recall@k = (queries where the gold passage appeared in the top k) / total queries
```

Measures the retriever alone, independent of the model. The RAG perplexity numbers
then measure what the model does with what it was given.

The `oracle` condition exists for a specific methodological reason: without it, a gain
from `retrieved` could not be distinguished from the model simply preferring longer
prompts, and the headroom left for a better retriever would be invisible.

**Corpus caveat:** the corpus includes validation contexts. That is what a knowledge
base *is* — retrieval can only succeed if the answer is somewhere in it — and no model
weights ever see it, so it is not training leakage. But it does mean these numbers
describe the optimistic case where the answer is definitely present.

Implementation: [`src/rag/`](../src/rag/)

```bash
python -m src.rag.evaluate_rag --checkpoint artifacts/finetune/final
```

## Metric 6 — Memory footprint

`model.get_memory_footprint()` — the actual byte count of all parameters and buffers
in RAM, not the on-disk file size.

## What none of these metrics measure

- **Factual correctness.** Nothing here checks whether an answer is true. Low
  perplexity means the gold response was likely, not that the generated one is right.
- **Helpfulness or coherence** beyond the repetition heuristic.
- **Safety.** No toxicity, bias, or refusal-behaviour evaluation was run.

---

# Part 3 — Prompting guide

## The prompt template

Every model here was trained on exactly this format. Deviating from it degrades output
sharply.

**With context:**

```
### Instruction:
{your instruction}

### Input:
{your passage}

### Response:
```

**Without context:**

```
### Instruction:
{your instruction}

### Response:
```

Three rules the training data enforces:

1. The `### Input:` block is **omitted entirely** when there is no context — never left
   blank. The model was never shown an empty input section.
2. The prompt **ends** with `### Response:\n`. That is the generation trigger.
3. Blank lines between sections are part of the format.

**You normally don't type this yourself.** `build_prompt()` constructs it. It applies
automatically in the Gradio UI, in `python -m src.generate`, and in
`generate_for_instruction(...)`. You only need the raw template if calling
`generate(model, tokenizer, prompt, ...)` directly.

> **What happens if you skip the template:** the model reads plain text as already
> complete and emits EOS immediately — you get an **empty string**, not an error. This
> is correct behaviour and is covered by
> `tests/test_generation.py::test_untemplated_prompt_may_stop_immediately_without_error`.
> If a prompt returns nothing, this is almost always why.

## Decoding settings

| Setting | Factual tasks | Creative tasks |
|---|---|---|
| `do_sample` | **False** (greedy) | True |
| `temperature` | n/a when greedy | 0.9 – 1.2 |
| `top_k` / `top_p` | n/a when greedy | 50 / 0.95 |
| `repetition_penalty` | 1.1 | 1.1 |
| `max_new_tokens` | 60 – 128 | 128 – 200 |

**Use greedy decoding for anything factual.** Measured on the same checkpoint and
prompts, sampling at T=0.7 invented "$100 million in revenue" and "a tax increase" for
a passage containing neither; greedy copied "founded in 1947 by two engineers in a
garage" correctly. Greedy got 3/5 substantially right where sampling got 1/3.

Keep `repetition_penalty` at 1.1. Measured across 8 prompts × 6 seeds, the mean
repeated-4-gram ratio is 0.079 at 1.0 versus 0.003 at 1.1 — a 26× increase in
repetition without it.

## Per-model guidance

### `finetune` — use this one

The default and the best performer. Ask it to **manipulate text you provide**.

| Task | Perplexity | Use it? |
|---|---:|---|
| Extract from a passage | 4.95 | ✅ |
| Classify | 5.40 | ✅ |
| Summarise a passage | 6.88 | ✅ |
| Answer *from a passage* | 7.01 | ✅ |
| Answer from own knowledge | 21–27 | ❌ hallucinates |

```bash
python -m src.generate \
  --checkpoint artifacts/finetune/final \
  --instruction "According to the passage, what year was the company founded?" \
  --context "Acme Corporation was founded in 1947 by two engineers in a garage." \
  --greedy --max-new-tokens 60
```

### `lora` — use to demonstrate the technique

Behaves almost identically (15.08 vs 14.70 perplexity) while having trained 0.98% of
the weights. Same prompting rules. Its value is the comparison, not better output.

### `scratch` — use to show the contrast, not to answer questions

Perplexity 337. It produces the *shape* of a correct answer with meaningless content —
numbered lists for brainstorming, `label: items` for classification. Its worst
category is `closed_qa`, so **do not give it passages**; it cannot read them. Prompt it
with short open-ended instructions where format is all that shows.

### RAG mode — for open-domain questions

Turning on retrieval prepends a relevant passage, converting an open-QA prompt into a
closed-QA one (perplexity 25.75 → 14.01). Enable the checkbox in the UI. Works when
the answer exists in the Dolly corpus; BM25 is lexical, so it matches shared words, not
paraphrases — "the French capital" will not retrieve a passage that only says "Paris".

## Worked examples

**✅ Good — information supplied, model reshapes it**

```
### Instruction:
Extract the names of the two scientists mentioned.

### Input:
The experiment was designed by Marie Curie and later refined by Niels Bohr.

### Response:
```

**✅ Good — classification with the options given**

```
### Instruction:
Is the sentiment positive or negative? Answer with one word.

### Input:
I absolutely loved this film; it was the best thing I have seen all year.

### Response:
```

**❌ Bad — requires factual recall**

```
### Instruction:
What year did the Berlin Wall fall?

### Response:
```
It will answer confidently and may well be wrong. Supply the passage, or enable RAG.

**❌ Bad — requires arithmetic**

```
### Instruction:
What is 847 multiplied by 23?

### Response:
```
Not a capability at this scale. Not tested, and not expected to work.

## Known failure modes

Expect these — they are documented in the README's error analysis, and demonstrating
them deliberately is stronger than hoping they go unnoticed.

| Failure | Example |
|---|---|
| **Explicit constraints ignored** | "Answer in one word" → a full sentence |
| **Extraction over-generates** | Asked for red/white/green → returned "Red - yellow" |
| **Facts invented** | "Mercury (Latin for 'star-shaped planet')" |
| **Task silently substituted** | "Classify each as fruit or vegetable" → fluent prose, no classification |
| **Coherence drifts past ~40–60 tokens** | Early sentences on-topic, later ones wander |
| **Empty output** | Almost always a prompt missing the template |

## Quick reference

```bash
# Interactive UI (all models, RAG toggle, live decoding controls)
python -m src.app

# One-off factual query
python -m src.generate --checkpoint artifacts/finetune/final \
  --instruction "..." --context "..." --greedy

# Creative
python -m src.generate --checkpoint artifacts/finetune/final \
  --instruction "Write a poem about the sea." --temperature 1.0 --max-new-tokens 150

# Regenerate every score in this document
python -m src.evaluation.run_eval          --checkpoint artifacts/finetune/final --run-name finetune
python -m src.evaluation.instruction_eval  --checkpoint artifacts/finetune/final --run-name finetune
python -m src.rag.evaluate_rag             --checkpoint artifacts/finetune/final
python -m src.evaluation.quantize_eval     --checkpoint artifacts/finetune/final   # needs CUDA
```
