"""Render training curves from the JSON histories written by ``src.train``.

    python -m src.evaluation.plot_curve --runs finetune scratch

Design notes: the two runs sit on very different loss scales (a pretrained model
starts near 3, a randomly-initialised one near 11), so they get one panel each with
their own y-axis rather than being forced onto a shared or -- worse -- a dual axis.
Colour encodes the split (train vs validation) and stays consistent across panels, so
the same colour always means the same thing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REPORTS = REPO_ROOT / "reports"

# Validated categorical slots 1 and 2, plus ink/surface tokens. Text never wears a
# series colour -- the line beside the label carries identity.
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e3e2df"
TRAIN_COLOR = "#2a78d6"
VAL_COLOR = "#eb6834"


def load_history(run: str) -> tuple[list, list, dict]:
    path = REPORTS / f"{run}_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"no summary for run {run!r} at {path}")
    summary = json.loads(path.read_text())
    history = summary.get("history", [])
    train = [(h["step"], h["loss"]) for h in history if "loss" in h]
    val = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h]
    return train, val, summary


def plot(runs: list[str], output: Path) -> None:
    fig, axes = plt.subplots(
        1, len(runs), figsize=(6.2 * len(runs), 4.4), squeeze=False, facecolor=SURFACE
    )

    for ax, run in zip(axes[0], runs):
        train, val, summary = load_history(run)
        ax.set_facecolor(SURFACE)

        if train:
            ax.plot(*zip(*train), color=TRAIN_COLOR, linewidth=2, label="train loss")
        if val:
            ax.plot(
                *zip(*val), color=VAL_COLOR, linewidth=2, label="validation loss",
                marker="o", markersize=4, markeredgecolor=SURFACE, markeredgewidth=1,
            )
            # One direct label on the final validation point -- not every point.
            last_step, last_loss = val[-1]
            ax.annotate(
                f"{last_loss:.2f}",
                xy=(last_step, last_loss),
                xytext=(-4, 10),
                textcoords="offset points",
                color=TEXT_PRIMARY,
                fontsize=9,
                ha="right",
            )

        params = summary.get("parameters", {}).get("total", 0)
        ax.set_title(
            f"{run}  ({params/1e6:.1f}M params)",
            color=TEXT_PRIMARY, fontsize=12, pad=10, loc="left",
        )
        ax.set_xlabel("optimiser step", color=TEXT_SECONDARY, fontsize=10)
        ax.set_ylabel("cross-entropy loss", color=TEXT_SECONDARY, fontsize=10)
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
        ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)

        legend = ax.legend(frameon=False, fontsize=9, loc="upper right")
        for text in legend.get_texts():
            text.set_color(TEXT_SECONDARY)

    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, facecolor=SURFACE)
    print(f"wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=["finetune"])
    parser.add_argument("--output", default=str(REPORTS / "training_curve.png"))
    args = parser.parse_args()
    plot(args.runs, Path(args.output))


if __name__ == "__main__":
    main()
