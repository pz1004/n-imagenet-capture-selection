"""Build the budget, event-span and correction/loss panels from the verified result tables."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
from matplotlib import font_manager

INK, MUTED, BLUE, RUST, GRID = "#20272C", "#485457", "#115C73", "#8F482F", "#D2D9D9"


def typography(font_dir):
    if font_dir is not None:
        for name in ("arial.ttf", "arialbd.ttf"):
            if (font_dir / name).is_file():
                font_manager.fontManager.addfont(font_dir / name)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial","Liberation Sans","DejaVu Sans"],
        "font.size": 9, "axes.labelsize": 9, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
        "axes.linewidth": .7, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "xtick.color": INK,
        "ytick.color": INK, "text.color": INK, "legend.fontsize": 8.5, "legend.frameon": False,
        "legend.fancybox": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    })

RESULTS = HERE / "results"
MODELS = ("R34-Hist", "CNX-DiST", "EventCLIP")
RULES = ("replacement", "averaging")
UNIFORM = "#784832"
INTERVAL = "#e6e8e8"
X = np.arange(101)


def rows(file):
    with (RESULTS / file).open(newline="") as fp:
        return list(csv.DictReader(fp))


def export(fig, stem):
    for suffix in ("pdf", "png"):
        fig.savefig(FIGURES / f"{stem}.{suffix}", dpi=300)
    plt.close(fig)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.5, pad=2)
    ax.set_axisbelow(True)


def budgets(followup):
    all_rows = rows("budget_curves.csv")
    indexed = {(m, rule, alloc): [[float(r[k]) for k in ("budget", "value", "whole_lo", "whole_hi")]
                                 for r in all_rows if (r["model"], r["rule"], r["allocation"], r["path"])
                                 == (m, rule, alloc, followup)]
               for m in MODELS for rule in RULES for alloc in ("directed", "random")}
    fig, axes = plt.subplots(2, 3, figsize=(160/25.4, 83/25.4), sharex=True, sharey="row")
    fig.subplots_adjust(left=.115, right=.970, bottom=.213, top=.922, hspace=.31, wspace=.15)
    for c, model in enumerate(MODELS):
        for i, rule in enumerate(RULES):
            ax = axes[i, c]
            if i == 0:
                ax.set_title(model, fontsize=9.3, weight="bold", pad=5)
            if c == 0:
                ax.set_ylabel(rule.capitalize(), fontsize=8.6)
            if followup == "square":
                ax.axhspan(-1, 1, color=INTERVAL, zorder=-5)
                ax.set(ylim=((-3.8, 1.15), (-1.1, 1.75))[i],
                       yticks=((-3,-2,-1,0,1), (-1,0,1))[i])
            else:
                ax.set(ylim=((-16.5,1.),(-3.6,.4))[i], yticks=((-15,-10,-5,0), (-3,-2,-1,0))[i])
            ax.axhline(0, color=MUTED, lw=.48)
            ax.axvline(30, color=MUTED, ls=":", lw=.65)
            ax.grid(axis="y", color=GRID, lw=.42, zorder=-4)
            for alloc, color, ls in (("random", UNIFORM, "--"), ("directed", BLUE, "-")):
                budget, obs, lo, hi = np.asarray(indexed[model, rule, alloc]).T
                np.testing.assert_array_equal(budget, X)
                band = ax.fill_between(X, lo, hi, color=color, alpha=.13, lw=0)
                # Verify that the vector band contains every reported pointwise endpoint.
                vertices = band.get_paths()[0].vertices
                for k in range(101):
                    edges = vertices[vertices[:, 0] == k, 1]
                    np.testing.assert_allclose([edges.min(), edges.max()], [lo[k], hi[k]], atol=1e-12)
                line, = ax.plot(X, obs, ls=ls, lw=1.15, color=color)
                np.testing.assert_array_equal(line.get_ydata(), obs)
                ax.plot(30, obs[30], marker="o" if alloc == "directed" else "s", ms=3.4,
                        mec=color, mew=.7, mfc=color if alloc == "directed" else "white")
            ax.set(xlim=(0,100), xticks=[0,30,60,100])
            style(ax)
    fig.text(.017, .566, ("Square" if followup == "square" else "Horizontal") + " − continuation (points)",
             rotation=90, ha="center", va="center", fontsize=8.7)
    fig.text(.55, .123, "Photographs receiving a follow-up (%)", ha="center", fontsize=8.7)
    handles = [Line2D([], [], color=BLUE, lw=1.2, marker="o", ms=3.8, label="Directed"),
               Line2D([], [], color=UNIFORM, lw=1.2, ls="--", marker="s", mfc="white", ms=3.8, label="Random (expected)")]
    if followup == "square":
        handles.append(Patch(facecolor=INTERVAL, edgecolor="none", label="±1-point margin"))
    fig.legend(handles=handles, ncols=len(handles), loc="lower center", bbox_to_anchor=(.54, .005),
               handlelength=2.0, columnspacing=1.7, fontsize=8.4)
    export(fig, "Fig_budget_" + followup)


def mechanism():
    table = rows("mechanism.csv")
    idx = {(r["model"], r["rule"], r["allocation"], r["path"]): r for r in table}
    fig, axes = plt.subplots(1, 2, figsize=(160/25.4, 57/25.4), sharey=True)
    fig.subplots_adjust(left=.273, right=.985, bottom=.31, top=.865, wspace=.17)
    ypos = (3.55,2.76,1.38,.59)
    for ax, model in zip(axes, MODELS):
        ax.set_title(model, fontsize=9.2, pad=2, weight="bold")
        misc = [(rule, alloc) for rule in RULES for alloc in ("directed", "random")]
        for center,(rule, alloc) in zip(ypos,misc):
            sq = idx[model,rule,alloc,"square"]
            cont = idx[model,rule,alloc,"continue"]
            dif = [float(sq[q]) - float(cont[q]) for q in ("corrections","losses")]
            np.testing.assert_allclose((dif[0] - dif[1]) / 360, float(sq["accuracy"]) - float(cont["accuracy"]))
            for j,(v,fc,ec) in enumerate(zip(dif,(BLUE,"white"),(BLUE,RUST))):
                bars = ax.barh(center + (.14 if j == 0 else -.14), v, height=.25, color=fc, edgecolor=ec,
                               linewidth=.7, hatch=(None,"////")[j], zorder=3)
                np.testing.assert_allclose(bars[0].get_width(),v)
        ax.set(xlim=(0,510),xticks=[0,100,200,300,400,500], ylim=(.17,3.98))
        ax.grid(axis="x",color=GRID,lw=.5)
        ax.tick_params(axis="y",length=0)
        ax.spines["left"].set_visible(False)
        style(ax)
    axes[0].set(yticks=ypos,yticklabels=("Directed","Random","Directed","Random"))
    for y, h in ((3.13,"Replacement"),(.96,"Averaging")):
        axes[0].text(-.72, y, h, ha="left", va="center", fontweight="bold", fontsize=8.1,
                     transform=axes[0].get_yaxis_transform())
    fig.text(.63,.166,"Additional photographs, square − continuation",ha="center",fontsize=8.5)
    handles = [Patch(color=BLUE,label="Errors corrected"),Patch(facecolor="white",edgecolor=RUST,hatch="////",label="Correct predictions overturned")]
    fig.legend(handles=handles,ncols=2,loc="lower center",bbox_to_anchor=(.56,.005),fontsize=8.2,handlelength=1.6)
    export(fig, "Fig_mechanism_reference")


def timing():
    times = rows("timing.csv")
    idx = {(r["model"],r["path"],int(r["extra_delay_ms"])):float(r["total_ms"]) for r in times
           if r["allocation"] == "directed" and int(r["budget"]) == 30}
    acc = {(r["model"],r["path"]):float(r["accuracy"]) for r in rows("mechanism.csv")
           if r["allocation"] == "directed" and r["rule"] == "averaging"}
    fig, axes = plt.subplots(1,3,figsize=(160/25.4, 58/25.4),sharex=True)
    fig.subplots_adjust(left=.080,right=.988,top=.878,bottom=.315,wspace=.26)
    paths = (("continue","Continuation",INK,"D"), ("horizontal","Horizontal",RUST,"s"),("square","6-mm square",BLUE,"o"))
    for c,(ax,model) in enumerate(zip(axes,MODELS)):
        ax.set_title(model,weight="bold",fontsize=9.1,pad=3)
        for k,(path,label,color,marker) in enumerate(paths):
            delay = [0] if k == 0 else [0,5,10,20]
            x = np.asarray([idx[model,path,d] for d in delay])
            y = np.full(len(x),acc[model,path])
            np.testing.assert_allclose(x - x[0], .3 * np.asarray(delay))
            ax.plot(x,y,color=color,lw=.85)
            ax.plot(x[0],y[0],color=color,marker=marker,ms=4.1,linestyle="none")
            if k:
                ax.plot(x[1:],y[1:],mec=color,mfc="white",marker=marker,ms=4.1,linestyle="none",mew=.86)
        vals = [acc[model,p[0]] for p in paths]
        ax.set(xlim=(15,23.35),xticks=[16,18,20,22],ylim=(min(vals)-.2,max(vals)+.23))
        ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1,2,2.5,5,10]))
        ax.grid(axis="y",color=GRID,lw=.5)
        style(ax)
    axes[0].set_ylabel("Cohort accuracy (%)",fontsize=8.5)
    fig.text(.54,.142,"Mean event span plus assumed delay (ms per photograph)",ha="center",fontsize=8.4)
    h = [Line2D([],[],color=col,marker=mark,linestyle="none",ms=4.3,label=label) for p,label,col,mark in paths]
    fig.legend(handles=h,loc="lower center",ncols=3,bbox_to_anchor=(.54,.00),columnspacing=1.6,handletextpad=.25,fontsize=8.4)
    export(fig, "Fig_budget_timing")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--output", type=Path, default=HERE / "figures")
    ap.add_argument("--font-dir", type=Path)
    cfg = ap.parse_args()
    RESULTS, FIGURES = cfg.results, cfg.output
    FIGURES.mkdir(parents=True, exist_ok=True)
    typography(cfg.font_dir)
    budgets("square")
    budgets("horizontal")
    mechanism()
    timing()
