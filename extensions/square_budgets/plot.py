"""Plot accuracy at fixed square-scan budgets from the verified policy results."""

import argparse
import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D

INK = "#20272C"
MUTED = "#485457"
BLUE = "#115C73"
RUST = "#8F482F"
GRID = "#D2D9D9"


def typography(font_dir):
    if font_dir and font_dir.is_dir():
        for name in ("arial.ttf", "arialbd.ttf"):
            if (font_dir / name).is_file():
                font_manager.fontManager.addfont(font_dir / name)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.labelcolor": INK,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "legend.fontsize": 8.5,
            "legend.frameon": False,
            "legend.fancybox": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


CURVES = Path(__file__).resolve().parent / "results/budget_curves.csv"
STYLES = {
    "msp": ("Low MSP", BLUE, "-", "o"),
    "entropy": ("High entropy", RUST, "--", "s"),
    "margin": ("Small margin", "#5E536E", "-.", "^"),
    "ridge": ("Learned gain", "#427257", ":", "D"),
    "uniform": ("Uniform", MUTED, "--", None),
    "oracle": ("Label-informed ceiling", INK, "-", None),
}


def load_curves():
    curves = {}
    with CURVES.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["model"], row["policy"]
            curves.setdefault(key, []).append((int(row["budget_pct"]), float(row["accuracy_pct"])))
    for key, values in curves.items():
        values.sort()
        if [budget for budget, _ in values] != list(range(101)):
            raise ValueError(f"Incomplete budget grid for {key}")
    return {key: np.asarray(values)[:, 1] for key, values in curves.items()}


def render(output, font_dir):
    typography(font_dir)
    curves = load_curves()
    budget = np.arange(101)
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(160 / 25.4, 108 / 25.4),
        sharex=True,
        sharey="row",
        gridspec_kw={"height_ratios": [1.55, 1]},
    )
    fig.subplots_adjust(left=0.108, right=0.98, top=0.904, bottom=0.232, hspace=0.31, wspace=0.14)
    for col, (model, title) in enumerate(
        (
            ("histogram", "(a) Event Histogram, ResNet-34"),
            ("convnext", "(b) DiST, ConvNeXt-Base"),
        )
    ):
        top, lower = axes[:, col]
        top.set_title(title, loc="left", fontsize=9.3, weight="bold")
        for i, (policy, (_, color, linestyle, marker)) in enumerate(STYLES.items()):
            if (model, policy) not in curves:
                continue
            accuracy = curves[model, policy]
            kwargs = dict(
                color=color,
                ls=linestyle,
                lw=1.15,
                marker=marker,
                ms=3.2,
                markevery=(3 + 5 * i, 23),
                mec=color,
                mfc="white" if policy != "msp" else color,
            )
            (line,) = top.plot(budget, accuracy, **kwargs)
            np.testing.assert_array_equal(line.get_ydata(), accuracy)
            if policy in ("entropy", "margin", "ridge"):
                difference = accuracy - curves[model, "msp"]
                (line,) = lower.plot(budget, difference, **kwargs)
                np.testing.assert_array_equal(line.get_ydata(), difference)
        top.set(ylim=(33, 56), yticks=[35, 40, 45, 50, 55])
        lower.set(ylim=(-0.75, 0.45), yticks=[-0.6, -0.3, 0, 0.3], xlabel="Photographs rescanned (%)")
        lower.axhline(0, color=BLUE, lw=0.8)
        for ax in (top, lower):
            ax.set(xlim=(0, 100), xticks=[0, 30, 60, 100])
            ax.axvline(30, color="#8E989B", ls=":", lw=0.7, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color=GRID, lw=0.55)
            ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Cohort accuracy (%)")
    axes[1, 0].set_ylabel("Difference from\nMSP (points)")
    handles = [
        Line2D(
            [],
            [],
            color=color,
            ls=style,
            marker=marker,
            ms=4,
            mfc=color if key == "msp" else "white",
            lw=1.25,
            label=name,
        )
        for key, (name, color, style, marker) in STYLES.items()
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncols=3,
        bbox_to_anchor=(0.53, 0.004),
        handlelength=2.3,
        columnspacing=1.8,
        handletextpad=0.5,
        fontsize=8.2,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="PDF or PNG destination")
    parser.add_argument("--font-dir", type=Path, help="Directory containing Arial or Arial Bold")
    args = parser.parse_args()
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    render(args.output, args.font_dir)
