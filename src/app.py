"""Gradio demo UI.

    python -m src.app                      # loads artifacts/finetune/final
    python -m src.app --share              # public link
    python -m src.app --checkpoints finetune=artifacts/finetune/final lora=artifacts/lora/final

Exposes every generation parameter as a live control rather than burying defaults, and
lets the RAG retriever be toggled on so the difference it makes is visible
side-by-side rather than only in a metrics table.

Models are loaded lazily and cached: the selector can list several checkpoints without
paying to load all of them up front.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import gradio as gr

from .data.format import build_prompt
from .data.load import DOLLY_REPO, load_normalised
from .generate import GenerationSettings, generate, load_for_inference
from .rag.retriever import BM25Retriever, build_context

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CHECKPOINTS = {
    "finetune (distilgpt2, full FT)": "artifacts/finetune/final",
    "lora (distilgpt2, r=16)": "artifacts/lora/final",
    "scratch (minGPT 22M)": "artifacts/scratch/final",
}

EXAMPLES = [
    ["Give three tips for learning to cook.", ""],
    ["Why do leaves change colour in autumn?", ""],
    ["Summarise the following passage in one sentence.",
     "The city council voted on Tuesday to approve funding for a new public library. "
     "The building will be constructed on the site of a former car park and is "
     "expected to open in three years."],
    ["Extract the names of the planets mentioned in this passage.",
     "The inner solar system contains Mercury, Venus, Earth and Mars, while the outer "
     "solar system is dominated by Jupiter and Saturn."],
    ["Write a short poem about a lighthouse in a storm.", ""],
]


class DemoState:
    """Lazily loads and caches models and the retriever."""

    def __init__(self, checkpoints: dict[str, str]):
        self.checkpoints = checkpoints
        self._models: dict[str, tuple] = {}
        self._retriever: BM25Retriever | None = None

    def model(self, label: str):
        if label not in self._models:
            path = self.checkpoints[label]
            resolved = REPO_ROOT / path
            self._models[label] = load_for_inference(
                str(resolved) if resolved.exists() else path
            )
        return self._models[label]

    def retriever(self) -> BM25Retriever:
        if self._retriever is None:
            dataset = load_normalised(DOLLY_REPO)
            corpus, seen = [], set()
            for context in dataset["context"]:
                text = (context or "").strip()
                if len(text) >= 200 and text not in seen:
                    seen.add(text)
                    corpus.append(text)
            self._retriever = BM25Retriever(corpus)
        return self._retriever


def build_ui(state: DemoState) -> gr.Blocks:
    with gr.Blocks(title="Small LM demo -- Dolly-15k") as demo:
        gr.Markdown(
            "# Small instruction-following LM\n"
            "Trained on `databricks/databricks-dolly-15k`. "
            "**These models are small and not factually reliable** -- output is "
            "frequently confident and wrong. See the README's error analysis."
        )

        with gr.Row():
            with gr.Column(scale=3):
                model_choice = gr.Dropdown(
                    choices=list(state.checkpoints),
                    value=list(state.checkpoints)[0],
                    label="Model",
                )
                instruction = gr.Textbox(
                    label="Instruction", lines=3,
                    placeholder="Ask for something...",
                )
                context = gr.Textbox(
                    label="Input / context (optional)", lines=4,
                    placeholder="Paste a passage the answer should come from.",
                )
                with gr.Row():
                    use_rag = gr.Checkbox(
                        label="Retrieve context (BM25 over Dolly passages)",
                        value=False,
                    )
                    top_k_docs = gr.Slider(
                        1, 5, value=3, step=1, label="Passages to retrieve"
                    )
                submit = gr.Button("Generate", variant="primary")

            with gr.Column(scale=2):
                gr.Markdown("### Decoding")
                max_new_tokens = gr.Slider(
                    0, 512, value=128, step=8, label="max_new_tokens"
                )
                do_sample = gr.Checkbox(label="Sample (uncheck for greedy)", value=True)
                temperature = gr.Slider(
                    0.1, 2.0, value=0.8, step=0.05, label="temperature"
                )
                top_k = gr.Slider(0, 200, value=50, step=5, label="top_k")
                top_p = gr.Slider(0.1, 1.0, value=0.95, step=0.01, label="top_p")
                repetition_penalty = gr.Slider(
                    1.0, 2.0, value=1.1, step=0.05, label="repetition_penalty"
                )
                seed = gr.Number(value=1234, precision=0, label="seed (blank = random)")

        output = gr.Textbox(label="Output", lines=8)
        with gr.Accordion("Prompt actually sent to the model", open=False):
            prompt_view = gr.Textbox(label="", lines=10)
        status = gr.Markdown("")

        gr.Examples(examples=EXAMPLES, inputs=[instruction, context])

        def run(
            model_label, instruction, context, use_rag, top_k_docs,
            max_new_tokens, do_sample, temperature, top_k, top_p,
            repetition_penalty, seed,
        ):
            started = time.time()
            model, tokenizer = state.model(model_label)

            effective_context = context or ""
            retrieval_note = ""
            if use_rag:
                results = state.retriever().search(
                    instruction, top_k=int(top_k_docs)
                )
                retrieved = build_context(results)
                if retrieved:
                    # Retrieved passages supplement anything typed in, rather than
                    # silently replacing it.
                    effective_context = (
                        f"{effective_context}\n\n{retrieved}".strip()
                        if effective_context else retrieved
                    )
                    retrieval_note = (
                        f" · retrieved {len(results)} passage(s), "
                        f"top score {results[0].score:.1f}"
                    )
                else:
                    retrieval_note = " · retrieval found nothing"

            prompt = build_prompt(instruction, effective_context)
            settings = GenerationSettings(
                max_new_tokens=int(max_new_tokens),
                temperature=float(temperature),
                top_k=int(top_k),
                top_p=float(top_p),
                do_sample=bool(do_sample),
                repetition_penalty=float(repetition_penalty),
                seed=int(seed) if seed is not None else None,
            )
            completion = generate(model, tokenizer, prompt, settings)
            elapsed = time.time() - started

            n_tokens = len(tokenizer(completion, add_special_tokens=False)["input_ids"])
            note = (
                f"{n_tokens} tokens in {elapsed:.2f}s{retrieval_note}"
                if completion else
                f"empty output (max_new_tokens={int(max_new_tokens)}){retrieval_note}"
            )
            return completion, prompt, note

        inputs = [
            model_choice, instruction, context, use_rag, top_k_docs,
            max_new_tokens, do_sample, temperature, top_k, top_p,
            repetition_penalty, seed,
        ]
        submit.click(run, inputs=inputs, outputs=[output, prompt_view, status])
        instruction.submit(run, inputs=inputs, outputs=[output, prompt_view, status])

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoints", nargs="*", default=None,
        help="label=path pairs; defaults to the three runs in artifacts/",
    )
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    if args.checkpoints:
        checkpoints = dict(pair.split("=", 1) for pair in args.checkpoints)
    else:
        # Only offer checkpoints that exist, so the dropdown never lists a model that
        # will fail to load when selected.
        checkpoints = {
            label: path
            for label, path in DEFAULT_CHECKPOINTS.items()
            if (REPO_ROOT / path).exists()
        }
    if not checkpoints:
        raise SystemExit(
            "No checkpoints found. Train one first: python -m src.train"
        )

    print("available models:")
    for label, path in checkpoints.items():
        print(f"  {label}  ->  {path}")

    build_ui(DemoState(checkpoints)).launch(
        server_name=args.host, server_port=args.port, share=args.share
    )


if __name__ == "__main__":
    main()
