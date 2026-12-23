# -*- coding: utf-8 -*-
"""ASC-style Figure 1: layered framework, stage policy network and climbing loop."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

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


def band(ax, x0, y0, x1, y1, fc, ec="#B7C4D6", ls="-", lw=0.55):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0.25,rounding_size=1.6",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=0))


def box(ax, x0, y0, x1, y1, text, fc, ec, fs=7.0, bold=False, ls="-", lw=0.7):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center",
            fontsize=fs, color="#1A1A1A", zorder=3, linespacing=1.28,
            fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, color="#33415C", lw=0.75, ls="-", ms=5.5):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                                mutation_scale=ms, shrinkA=0, shrinkB=0), zorder=4)


def fig1():
    fig = plt.figure(figsize=(7.1, 4.93), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 180)
    ax.set_ylim(25, 150)
    ax.axis("off")

    # ---------------- panel (a) ----------------
    ax.text(3, 147.0, "(a) Layered hierarchical framework and global scheduler",
            fontsize=8.8, fontweight="bold", color=NAVY)
    band(ax, 4, 121, 145, 142, "#EEF3FA", "#B7C4D6", "-")
    band(ax, 4, 103, 145, 119, "#FBFCFE", "#B7C4D6", "--")
    band(ax, 4, 86, 145, 101, "#F6F7EC", "#B7C4D6", "--")
    band(ax, 4, 75, 177, 83.5, "#F5F5F5", "#A0A4AA", "-")

    ax.text(7, 139.3, "Decision layer", fontsize=6.3, color=GREY, style="italic")
    ax.text(7, 116.8, "Stage-policy layer: three independent hybrid-action policies",
            fontsize=6.3, color=GREY, style="italic")
    ax.text(7, 98.5, "Execution layer", fontsize=6.3, color=GREY, style="italic")

    box(ax, 9, 123.5, 51, 136.0,
        "8-D state\nhand pressure · GPS distance · foot Y", "#F7FAFD", NAVY, fs=6.4)
    box(ax, 57, 123.5, 101, 136.0,
        "Discrete Actor–Critic\nstage policy", "#E7EFF8", NAVY, fs=7.0)
    box(ax, 107, 124.5, 128, 136.0, "$a\\in\\{0,1,2\\}$", "#FFFFFF", BLUE,
        fs=8.5, bold=True)
    arrow(ax, 51, 129.8, 57, 129.8)
    arrow(ax, 101, 129.8, 107, 129.8)

    box(ax, 149, 86, 177, 142,
        "Global scheduler\n\nstage switching\nposture settling\nmirror replay\nfailure reset",
        "#EEF3FA", BLUE, fs=6.8)
    arrow(ax, 149, 112, 145.5, 110, ls="--", color=BLUE)
    arrow(ax, 149, 94, 145.5, 93, ls="--", color=BLUE)

    # decision -> stage-policy layer (selection)
    arrow(ax, 117.5, 124.2, 117.5, 119.4, ls="--", color=BLUE)

    box(ax, 8, 104.5, 55, 113.5,
        "$\\pi_{\\mathrm{catch}}$: ground grasp\n19-D state · 2 servos", "#E3EEF9", BLUE, fs=6.6)
    box(ax, 59, 104.5, 106, 113.5,
        "$\\pi_{\\mathrm{tread}}$: step treading\n28-D state · 3 servos", "#FBEEE4", "#B56A3E", fs=6.6)
    box(ax, 110, 104.5, 145, 113.5,
        "$\\pi_{\\mathrm{upper}}$: upper-rung grasp\n15-D state · 2 servos", "#E7F1E1", "#4C7A34", fs=6.6)

    box(ax, 8, 87, 55, 96.5, "RobotRun1\njoint targets", "#EEF0DC", OLIVE, fs=6.5)
    box(ax, 59, 87, 106, 96.5, "RobotRun2\njoint targets", "#EEF0DC", OLIVE, fs=6.5)
    box(ax, 110, 87, 145, 96.5, "RobotRun3\njoint targets", "#EEF0DC", OLIVE, fs=6.5)
    for x in (31.5, 82.5, 127.5):
        arrow(ax, x, 104.2, x, 97.0)
        arrow(ax, x, 86.7, x, 83.9, color=OLIVE)

    box(ax, 4, 75, 177, 83.5,
        "Webots R2021a  ·  ROBOTIS OP2  ·  45° inclined ladder, 10 rungs, 0.07 m  ·  camera, GPS, IMU, touch",
        "#F5F5F5", "#9A9A9A", fs=6.2)
    # observation feedback to the decision layer
    ax.plot([4, 1.8], [79.2, 79.2], color="#33415C", lw=0.75, zorder=4)
    ax.plot([1.8, 1.8], [79.2, 129.8], color="#33415C", lw=0.75, zorder=4)
    arrow(ax, 1.8, 129.8, 8.4, 129.8)
    ax.text(2.4, 104, "observations", rotation=90, fontsize=5.8, color=GREY, ha="center", va="center")

    # ---------------- panel (b) ----------------
    ax.text(3, 70.5, "(b) Stage policy network", fontsize=8.8, fontweight="bold", color=NAVY)
    band(ax, 3, 31, 104, 68, "#FCFDFE", "#B7C4D6", "--")

    box(ax, 6, 53, 25, 66, "image\n$128\\times128$", "#DCE9F7", BLUE, fs=6.4)
    box(ax, 29, 53, 50, 66, "3×Conv + FC", "#DCE9F7", BLUE, fs=6.4)
    box(ax, 54, 53, 66, 66, "100-D\nfeature", "#DCE9F7", BLUE, fs=6.2)
    ax.add_patch(Circle((70, 59.5), 1.9, fc="#FFFFFF", ec=BLUE, lw=0.7, zorder=5))
    ax.text(70, 59.5, "+", fontsize=7.8, color=BLUE, ha="center", va="center", zorder=6)
    box(ax, 74, 53, 89, 66, "shared\ntrunk", "#DCE9F7", BLUE, fs=6.3)
    box(ax, 92, 59.5, 102, 67.0, "gate head\n$m$ logits", "#EDE7F5", PURPLE, fs=5.8)
    box(ax, 92, 51.0, 102, 58.5, "angle head\n$m$ Normals", "#FBEAE5", RED, fs=5.8)

    box(ax, 27, 37.0, 62, 47.0,
        "proprioceptive state\n$d_s$ = 19 / 28 / 15", "#E8F0E8", "#3C7A3C", fs=6.2)

    arrow(ax, 25, 59.5, 29, 59.5)
    arrow(ax, 50, 59.5, 54, 59.5)
    arrow(ax, 66, 59.5, 68.1, 59.5)
    arrow(ax, 71.9, 59.5, 74, 59.5)
    arrow(ax, 89, 59.5, 92, 59.5)
    # right-angle connector from the proprioceptive-state box to the fusion node
    ax.plot([62, 70], [47.2, 47.2], color="#3C7A3C", lw=0.75, zorder=4)
    arrow(ax, 70, 47.2, 70, 57.6, color="#3C7A3C")

    # ---------------- panel (c) ----------------
    ax.text(108, 70.5, "(c) Decision-centered climbing loop", fontsize=8.8, fontweight="bold", color=NAVY)
    band(ax, 108, 31, 177, 68, "#FCFDFE", "#B7C4D6", "--")

    box(ax, 120, 57.5, 166, 66.0,
        "Stage decision\n$a\\in\\{0,1,2\\}$", "#E4EDF7", NAVY, fs=7.1)
    box(ax, 110, 38.5, 130, 50.5, "0\nGround grasp", "#E3EEF9", BLUE, fs=6.4)
    box(ax, 133, 38.5, 153, 50.5, "1\nStep treading", "#FBEEE4", "#B56A3E", fs=6.4)
    box(ax, 156, 38.5, 174, 50.5, "2\nUpper grasp", "#E7F1E1", "#4C7A34", fs=6.4)

    arrow(ax, 134, 57.3, 120, 50.8)
    arrow(ax, 143, 57.3, 143, 50.8)
    arrow(ax, 152, 57.3, 165, 50.8)

    # return bus to the next decision
    for x in (120, 143, 165):
        ax.plot([x, x], [38.2, 35.0], color="#33415C", lw=0.75, zorder=4)
    ax.plot([109, 165], [35.0, 35.0], color="#33415C", lw=0.75, zorder=4)
    ax.plot([109, 109], [35.0, 61.8], color="#33415C", lw=0.75, zorder=4)
    arrow(ax, 109, 61.8, 119.8, 61.8)

    fig.savefig(OUT / "fig_architecture_v3.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "fig_architecture_v3.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved fig_architecture_v3")


if __name__ == "__main__":
    fig1()
