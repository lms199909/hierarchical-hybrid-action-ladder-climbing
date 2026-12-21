# -*- coding: utf-8 -*-
"""期刊风格绘图设置：细线条、无边框、克制配色、面板标号。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 色盲友好、印刷安全的克制配色（深蓝 / 砖红 / 墨绿 / 紫 / 赭黄）
PALETTE = ["#33608C", "#B04A42", "#4A7C59", "#7A6795", "#C08A2E"]
GRAY = "#4D4D4D"
LIGHT = "#EDEDED"
EDGE = "#333333"


def apply(font_size=8, for_cn=True):
    if for_cn:
        for n in ("msyh.ttc", "simhei.ttf", "simsun.ttc"):
            p = Path(r"C:\Windows\Fonts") / n
            if p.exists():
                font_manager.fontManager.addfont(str(p))
                plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(p)).get_name()
                break
    plt.rcParams.update({
        "font.size": font_size,
        "axes.labelsize": font_size + 0.5,
        "axes.titlesize": font_size + 0.5,
        "xtick.labelsize": font_size - 0.5,
        "ytick.labelsize": font_size - 0.5,
        "legend.fontsize": font_size - 1,
        "axes.linewidth": 0.6,
        "axes.edgecolor": EDGE,
        "axes.labelcolor": EDGE,
        "xtick.color": EDGE,
        "ytick.color": EDGE,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": "#BFBFBF",
        "grid.linewidth": 0.4,
        "grid.linestyle": (0, (1, 2)),
        "legend.frameon": False,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "axes.unicode_minus": False,
    })


def panel_label(ax, text, x=-0.10, y=1.03):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="bottom", ha="left", color="#1A1A1A")


def soft_grid(ax, axis="y"):
    ax.grid(True, axis=axis, alpha=0.9)
    ax.set_axisbelow(True)
