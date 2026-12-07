"""Headline figure: estimated vs. true uplift on the Trial 2 benchmark, for the
pooled hierarchical model and the slot-holdout baseline.

Reads only the committed score files, so it runs without the benchmark data:

    .venv/bin/python figures/make_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
SCORES = ROOT / "trial2-pilot" / "scores"
OUT = Path(__file__).resolve().parent

THEMES = {
    "light": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6",
                  model="#257de0", baseline="#f47230"),
    "dark": dict(surface="#0d1117", text="#efefef", muted="#9c9c9c", grid="#30363d",
                 model="#338ced", baseline="#e76624"),
}


def k(x, _=None):
    return ("−" if x < 0 else "") + f"${abs(x) / 1000:,.0f}k"


def panel(ax, df, color, title, t):
    lim = (-10000, 26000)
    ax.plot(lim, lim, ls=(0, (4, 3)), lw=1, color=t["muted"], zorder=1)
    ax.axhline(0, color=t["grid"], lw=1, zorder=0)
    ax.axvline(0, color=t["grid"], lw=1, zorder=0)
    for _, r in df.iterrows():
        ax.plot([r.truth, r.truth], [r.lo90, r.hi90], color=color, lw=2, alpha=0.45,
                solid_capstyle="round", zorder=2)
    hit, miss = df[df.covered], df[~df.covered]
    ax.scatter(hit.truth, hit.uplift_estimate, s=42, color=color, edgecolor=t["surface"],
               linewidth=1.5, zorder=3, label="90% range contains truth")
    ax.scatter(miss.truth, miss.uplift_estimate, s=42, facecolor=t["surface"], edgecolor=color,
               linewidth=2, zorder=3, label="90% range misses truth")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    ax.xaxis.set_major_formatter(FuncFormatter(k))
    ax.yaxis.set_major_formatter(FuncFormatter(k))
    ax.set_title(title, loc="left", fontsize=11, color=t["text"], pad=10)
    ax.set_xlabel("True uplift over the pilot", color=t["muted"])
    ax.tick_params(colors=t["muted"], length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(color=t["grid"], lw=0.6)
    ax.set_axisbelow(True)
    ax.text(21500, 24500, "perfect estimate", ha="right", va="center",
            fontsize=8, color=t["muted"])
    leg = ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=t["text"])
    for h in leg.legend_handles:
        h.set_sizes([36])


def main():
    pooled = pd.read_csv(SCORES / "scored_per_studio_pooled.csv")
    slot = pd.read_csv(SCORES / "prod_scored_per_studio.csv")
    for name, t in THEMES.items():
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True, facecolor=t["surface"])
        for ax in axes:
            ax.set_facecolor(t["surface"])
        panel(axes[0], pooled, t["model"],
              f"Hierarchical model (pooled), {len(pooled)} studios\n"
              f"{pooled.covered.mean():.0%} of ranges contain the truth · "
              f"average error ${pooled.error.abs().mean():,.0f}", t)
        panel(axes[1], slot, t["baseline"],
              f"Slot-holdout baseline, {len(slot)} studios\n"
              f"{slot.covered.mean():.0%} of ranges contain the truth · "
              f"average error ${slot.error.abs().mean():,.0f}", t)
        axes[0].set_ylabel("Estimated uplift (dot) and 90% range (bar)", color=t["muted"])
        fig.suptitle("Trial 2: estimated vs. true revenue uplift per studio (synthetic benchmark)",
                     x=0.06, ha="left", fontsize=13, color=t["text"], y=0.99)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(OUT / f"trial2_estimate_vs_truth_{name}.png", dpi=160, facecolor=t["surface"],
                    bbox_inches="tight", pad_inches=0.25)
        plt.close(fig)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
