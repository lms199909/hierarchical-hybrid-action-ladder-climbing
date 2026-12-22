# -*- coding: utf-8 -*-
"""ASC-style Figure 3: training data flow organised as functional lanes."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures_en"

NAVY = "#1F3E6E"
BLUE = "#3B6FA8"
OLIVE = "#6E7318"
PURPLE = "#5B3E8C"
GREY = "#4A4A5A"
RED = "#A84A2A"

plt.rcParams["font.family"] = "Arial"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["mathtext.fontset"] = "dejavusans"


def lane(ax, x0, x1, y0, y1, fc, label):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0.2,rounding_size=1.2",
                                fc=fc, ec="none", zorder=0))
    ax.text(x0 + 2.0, y1 - 2.6, label, ha="left", va="top", fontsize=6.2,
            color=GREY, style="italic", zorder=1)


def box(ax, x0, y0, x1, y1, text, fc, ec, fs=7.0, lw=0.75, ls="-"):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0.3,rounding_size=1.0",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center",
            fontsize=fs, color="#1A1A1A", zorder=3, linespacing=1.3)


def arrow(ax, x0, y0, x1, y1, color="#33415C", lw=0.75, ls="-", ms=5.5):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                                mutation_scale=ms, shrinkA=0, shrinkB=0), zorder=4)


def poly_arrow(ax, points, color="#33415C", lw=0.75, ls="-", ms=5.5):
    """Orthogonal multi-segment connector with an arrowhead on the last segment."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=4,
            solid_capstyle="butt", solid_joinstyle="round")
    arrow(ax, points[-2][0], points[-2][1], points[-1][0], points[-1][1],
          color=color, lw=lw, ls=ls, ms=ms)


def fig3():
    fig = plt.figure(figsize=(7.1, 3.55), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 90)
    ax.axis("off")

    lane(ax, 2, 64, 14, 88, "#F4F5EC", "Environment & observations")
    lane(ax, 66, 102, 14, 88, "#EEF4FB", "Agents")
    lane(ax, 104, 140, 14, 88, "#F6F6F8", "Experience")
    lane(ax, 142, 177, 14, 88, "#F3EEF9", "Optimisation")

    box(ax, 4, 46, 36, 70,
        "Webots environment\nOP2 · 45° ladder\n$128\\times128$ camera", "#EEF0DC", OLIVE, fs=6.6)
    box(ax, 42, 52, 62, 64, "observation\nassembly", "#E4EDF7", NAVY, fs=6.2)
    box(ax, 68, 54, 100, 70, "Decision agent\n8-D state → 3 actions", "#DCE9F7", BLUE, fs=6.3)
    box(ax, 68, 28, 100, 44,
        "Stage agents\n$\\pi_{\\mathrm{catch}}$ (2) · $\\pi_{\\mathrm{tread}}$ (3) · $\\pi_{\\mathrm{upper}}$ (2)",
        "#DCE9F7", BLUE, fs=6.0)
    box(ax, 106, 40, 136, 60, "Rule expectation\n$\\pm$10 reward", "#F3F6FA", "#8898AA", fs=6.2)
    box(ax, 106, 68, 138, 80, "1-step buffer\n$(s, a, r)$", "#FFFFFF", GREY, fs=6.1)
    box(ax, 106, 16, 138, 28, "episode buffer\n$(s, a, r)$", "#FFFFFF", GREY, fs=6.1)
    box(ax, 144, 44, 174, 62, "PPO update\nGAE · clip 0.2", "#EDE7F5", PURPLE, fs=6.3)
    box(ax, 146, 20, 172, 36, "Checkpoints\nper stage", "#FBEAE5", RED, fs=6.1)
    box(ax, 2, 4, 177, 12,
        "Supervisor: resetFlag · pose jitter · random seed", "#F5F5F5", "#8C8C8C", fs=6.1)

    arrow(ax, 36, 58, 42, 58)
    poly_arrow(ax, [(62, 61), (65, 61), (65, 64), (68, 64)])
    poly_arrow(ax, [(62, 55), (65, 55), (65, 40), (68, 40)])
    poly_arrow(ax, [(100, 66), (103, 66), (103, 74), (106, 74)])
    poly_arrow(ax, [(100, 34), (103, 34), (103, 22), (106, 22)])
    poly_arrow(ax, [(106, 48), (103, 48), (103, 60), (100, 60)], ls="--")
    poly_arrow(ax, [(138, 74), (141, 74), (141, 56), (144, 56)])
    poly_arrow(ax, [(138, 22), (141, 22), (141, 50), (144, 50)])
    arrow(ax, 159, 44, 159, 36)
    poly_arrow(ax, [(28, 12), (28, 46)], ls="--", color="#555555")
    poly_arrow(ax, [(68, 36), (34, 36), (34, 46)])
    ax.text(51, 39.0, "actions (RobotRun1–3)", fontsize=5.9, color="#33415C", ha="center", va="bottom")

    fig.savefig(OUT / "fig_training.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "fig_training.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved fig_training")


if __name__ == "__main__":
    fig3()
