"""Automated instruction-following eval: 15 prompt/rubric pairs.

Perplexity measures next-token prediction; it says nothing about whether the model
*did what it was told*. A model can improve on one while getting worse at the other.
This module scores the second thing directly.

Each prompt carries a rubric of independent, mechanically-checkable assertions --
"produced at least three numbered items", "mentioned Paris", "did not simply echo the
instruction back". The score is the fraction of checks passed, so a model gets partial
credit for getting the format right while getting the content wrong, which is exactly
the failure mode this project's model exhibits.

**Why not LLM-as-judge:** it needs an API key, costs money per run, and is itself
non-deterministic -- a poor fit for something that should be reproducible and runnable
in CI. The trade-off is that these rubrics check shallow, verifiable properties rather
than genuine answer quality. That limit is real and is stated in the README.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..generate import GenerationSettings, generate_for_instruction, load_for_inference
from .prompts import is_degenerate

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


# --- check primitives -------------------------------------------------------------


@dataclass
class Check:
    """One assertion about an output, with a human-readable name."""

    name: str
    predicate: Callable[[str], bool]

    def run(self, output: str) -> bool:
        try:
            return bool(self.predicate(output))
        except Exception:
            return False


def contains_any(*words: str) -> Callable[[str], bool]:
    return lambda o: any(w.lower() in o.lower() for w in words)


def contains_all(*words: str) -> Callable[[str], bool]:
    return lambda o: all(w.lower() in o.lower() for w in words)


def excludes(*words: str) -> Callable[[str], bool]:
    return lambda o: not any(w.lower() in o.lower() for w in words)


def min_list_items(n: int) -> Callable[[str], bool]:
    """At least ``n`` items, counting numbered, bulleted, or newline-separated lines."""

    def _check(output: str) -> bool:
        numbered = re.findall(r"(?m)^\s*\d+[\.\)]\s+\S", output)
        bulleted = re.findall(r"(?m)^\s*[-*•]\s+\S", output)
        if max(len(numbered), len(bulleted)) >= n:
            return True
        lines = [l for l in output.splitlines() if l.strip()]
        return len(lines) >= n

    return _check


def word_count_between(low: int, high: int) -> Callable[[str], bool]:
    return lambda o: low <= len(o.split()) <= high


def max_sentences(n: int) -> Callable[[str], bool]:
    def _check(output: str) -> bool:
        sentences = [s for s in re.split(r"[.!?]+", output) if s.strip()]
        return len(sentences) <= n

    return _check


def non_degenerate() -> Callable[[str], bool]:
    return lambda o: not is_degenerate(o)


def does_not_echo(instruction: str, threshold: float = 0.6) -> Callable[[str], bool]:
    """Fails if the output is largely a copy of the instruction.

    Echoing is a common small-model failure that superficially looks like a response,
    and it would otherwise sail past every content check that greps for a keyword --
    because the keyword is right there in the instruction it copied.
    """
    instr_words = {w.lower().strip(".,:;!?") for w in instruction.split() if len(w) > 3}

    def _check(output: str) -> bool:
        out_words = {w.lower().strip(".,:;!?") for w in output.split() if len(w) > 3}
        if not out_words or not instr_words:
            return True
        overlap = len(out_words & instr_words) / len(out_words)
        return overlap < threshold

    return _check


def matches(pattern: str) -> Callable[[str], bool]:
    return lambda o: re.search(pattern, o, re.IGNORECASE) is not None


# --- the rubric set ---------------------------------------------------------------


@dataclass
class RubricPrompt:
    id: str
    category: str
    instruction: str
    context: str = ""
    checks: list[Check] = field(default_factory=list)


def _build_prompts() -> list[RubricPrompt]:
    P: list[RubricPrompt] = []

    def add(id, category, instruction, context, checks):
        P.append(
            RubricPrompt(
                id=id, category=category, instruction=instruction, context=context,
                checks=[Check(n, p) for n, p in checks]
                + [Check("non_degenerate", non_degenerate())]
                + [Check("does_not_echo_instruction", does_not_echo(instruction))],
            )
        )

    add("closed_qa_capital", "closed_qa",
        "Using only the passage below, what is the capital of Australia?",
        "Australia is a country in the southern hemisphere. Its capital is Canberra, "
        "although Sydney and Melbourne are considerably larger cities.",
        [("mentions_canberra", contains_any("canberra"))])

    add("closed_qa_year", "closed_qa",
        "According to the passage, in what year was the company founded?",
        "Acme Corporation was founded in 1947 by two engineers in a garage. It now "
        "employs over 4,000 people worldwide.",
        [("mentions_1947", contains_any("1947"))])

    add("extract_list", "information_extraction",
        "List the three colours mentioned in the passage, separated by commas.",
        "The flag has a red stripe at the top, a white stripe in the middle, and a "
        "green stripe at the bottom.",
        [("mentions_all_three", contains_all("red", "white", "green")),
         ("uses_commas", matches(r","))])

    add("extract_names", "information_extraction",
        "Extract the names of the two scientists mentioned in this passage.",
        "The experiment was designed by Marie Curie and later refined by Niels Bohr, "
        "though neither published the results at the time.",
        [("mentions_curie", contains_any("curie")),
         ("mentions_bohr", contains_any("bohr"))])

    add("classify_single", "classification",
        "Is the following sentence positive or negative in sentiment? "
        "Answer with one word.",
        "I absolutely loved this film; it was the best thing I have seen all year.",
        [("says_positive", contains_any("positive")),
         ("is_short", word_count_between(1, 25))])

    add("classify_animal", "classification",
        "Classify the following as either a mammal or a bird: eagle.", "",
        [("says_bird", contains_any("bird")),
         ("is_short", word_count_between(1, 30))])

    add("summarize_one_sentence", "summarization",
        "Summarise the following passage in a single sentence.",
        "The city council voted on Tuesday to approve funding for a new public "
        "library. The building will be constructed on the site of a former car park "
        "and is expected to open in three years. Council members said the project "
        "would serve the growing population in the eastern districts.",
        [("at_most_two_sentences", max_sentences(2)),
         ("mentions_library", contains_any("library")),
         ("is_shorter_than_source", lambda o: len(o.split()) < 55)])

    add("summarize_brief", "summarization",
        "Summarise this in under 20 words.",
        "Rainfall across the region was significantly above average this spring, "
        "leading to flooding in low-lying areas and delaying the planting season for "
        "many farmers, who now expect a reduced harvest.",
        [("under_25_words", word_count_between(1, 25)),
         ("mentions_topic", contains_any("rain", "flood", "harvest", "farm"))])

    add("brainstorm_three", "brainstorming",
        "Give exactly three ideas for reducing household energy use. "
        "Number them 1, 2, 3.", "",
        [("has_three_items", min_list_items(3)),
         ("is_numbered", matches(r"(?m)^\s*1[\.\)]"))])

    add("brainstorm_five", "brainstorming",
        "List five items someone should pack for a camping trip.", "",
        [("has_five_items", min_list_items(5))])

    add("open_qa_water", "open_qa",
        "What is the chemical formula for water?", "",
        [("mentions_h2o", contains_any("h2o", "h₂o", "hydrogen"))])

    add("open_qa_sun", "open_qa",
        "Why does the sun appear to rise in the east?", "",
        [("mentions_rotation", contains_any("rotat", "spin", "turn", "axis", "east")),
         ("is_substantive", word_count_between(5, 200))])

    add("creative_short", "creative_writing",
        "Write a two-line rhyming couplet about rain.", "",
        [("has_content", word_count_between(3, 60)),
         ("mentions_rain", contains_any("rain", "drop", "wet", "storm", "cloud"))])

    add("format_uppercase", "instruction_format",
        "Reply with the single word YES in capital letters and nothing else.", "",
        [("contains_yes", contains_any("yes")),
         ("is_very_short", word_count_between(1, 10))])

    add("format_no_list", "instruction_format",
        "Answer in one plain sentence without using a list: what is a bicycle?", "",
        [("no_bullets", excludes("\n-", "\n*", "\n1.")),
         ("at_most_two_sentences", max_sentences(2)),
         ("mentions_bicycle_concept", contains_any("wheel", "ride", "pedal", "transport", "vehicle", "bike"))])

    return P


RUBRIC_PROMPTS: list[RubricPrompt] = _build_prompts()


# --- runner -----------------------------------------------------------------------


def run_instruction_eval(
    model, tokenizer, settings: GenerationSettings | None = None
) -> dict:
    """Score a model against every rubric. Returns per-prompt and aggregate results."""
    settings = settings or GenerationSettings(
        max_new_tokens=96, temperature=0.7, seed=1234
    )

    results = []
    for prompt in RUBRIC_PROMPTS:
        output = generate_for_instruction(
            model, tokenizer, prompt.instruction, prompt.context, settings
        )
        checks = [{"name": c.name, "passed": c.run(output)} for c in prompt.checks]
        n_passed = sum(c["passed"] for c in checks)
        results.append(
            {
                "id": prompt.id,
                "category": prompt.category,
                "instruction": prompt.instruction,
                "output": output,
                "checks": checks,
                "n_passed": n_passed,
                "n_checks": len(checks),
                "score": n_passed / len(checks) if checks else 0.0,
            }
        )

    total_checks = sum(r["n_checks"] for r in results)
    total_passed = sum(r["n_passed"] for r in results)

    by_category: dict[str, list[float]] = {}
    for r in results:
        by_category.setdefault(r["category"], []).append(r["score"])

    return {
        "overall_score": total_passed / total_checks if total_checks else 0.0,
        "checks_passed": total_passed,
        "checks_total": total_checks,
        "prompts_fully_passed": sum(1 for r in results if r["score"] == 1.0),
        "prompts_total": len(results),
        "by_category": {
            k: round(sum(v) / len(v), 4) for k, v in sorted(by_category.items())
        },
        "results": results,
    }


def format_report(name: str, report: dict) -> str:
    lines = [f"# Instruction-following eval -- `{name}`\n"]
    lines.append(
        f"**Overall: {report['checks_passed']}/{report['checks_total']} checks passed "
        f"({report['overall_score']:.1%})**  \n"
        f"Prompts passing every check: {report['prompts_fully_passed']}/"
        f"{report['prompts_total']}\n"
    )
    lines.append("\n## By category\n")
    lines.append("| Category | Mean score |")
    lines.append("|---|---:|")
    for cat, score in sorted(report["by_category"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {cat} | {score:.1%} |")

    lines.append("\n## Per prompt\n")
    for r in report["results"]:
        status = "PASS" if r["score"] == 1.0 else f"{r['n_passed']}/{r['n_checks']}"
        lines.append(f"\n### `{r['id']}` -- {status}\n")
        lines.append(f"**Instruction:** {r['instruction']}\n")
        lines.append(f"**Output:**\n\n```\n{r['output'].strip()}\n```\n")
        failed = [c["name"] for c in r["checks"] if not c["passed"]]
        lines.append(f"_Failed checks: {', '.join(failed) if failed else 'none'}_\n")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    run_name = args.run_name or Path(args.checkpoint).parent.name
    model, tokenizer = load_for_inference(args.checkpoint)
    report = run_instruction_eval(
        model, tokenizer,
        GenerationSettings(
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            seed=args.seed,
        ),
    )

    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{run_name}_instruction_eval.md").write_text(
        format_report(run_name, report)
    )
    (reports_dir / f"{run_name}_instruction_eval.json").write_text(
        json.dumps(report, indent=2)
    )

    print(f"{run_name}: {report['checks_passed']}/{report['checks_total']} checks "
          f"({report['overall_score']:.1%}), "
          f"{report['prompts_fully_passed']}/{report['prompts_total']} prompts perfect")
    for cat, score in sorted(report["by_category"].items(), key=lambda kv: -kv[1]):
        print(f"  {cat:22s} {score:.1%}")


if __name__ == "__main__":
    main()
