# -*- coding: utf-8 -*-
"""训练结构示意图：(a) 分层混合动作框架；(b) 阶段网络结构（含参数量）。

用法:
    python tools/viz/viz_network.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures"
PARAM_FILE = OUT / "param_counts.json"

C_BOX = "#DCE6F1"
C_KEY = "#1F3E6E"
C_EDGE = "#5B7CA6"


def setup():
    for n in ("msyh.ttc", "simhei.ttf", "simsun.ttc"):
        p = Path(r"C:\Windows\Fonts") / n
        if p.exists():
            font_manager.fontManager.addfont(str(p))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(p)).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def box(ax, x, y, w, h, text, fc=C_BOX, fs=9, ec=C_EDGE, lw=1.2, bold=False):
    p = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                       boxstyle="round,pad=0.012,rounding_size=0.02",
                       fc=fc, ec=ec, lw=lw, zorder=2)
    ax.add_patch(p)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=3,
            color=C_KEY if bold else "#222",
            fontweight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2, text=None, fs=8):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                        lw=1.3, color="#666", zorder=1)
    ax.add_patch(a)
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.018, text, ha="center", fontsize=fs, color="#555")


def load_params():
    if PARAM_FILE.exists():
        return {r["stage"]: r for r in json.load(open(PARAM_FILE, encoding="utf-8"))}
    return {}


def panel_framework(ax):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("(a) 分层混合动作框架", fontsize=11)

    box(ax, 0.5, 0.90, 0.46, 0.10, "Webots 环境\n(OP2 + 45° 斜梯)", fs=9)
    box(ax, 0.5, 0.73, 0.42, 0.09, "全局调度器\n(阶段切换 / 姿态复位 / 失败重置)", fs=8.5)
    arrow(ax, 0.5, 0.85, 0.5, 0.78)

    box(ax, 0.5, 0.56, 0.40, 0.09, "高层决策网络 (离散 AC)\n8 维状态 → 3 类阶段", fc="#E8DDF0", fs=8.5)
    arrow(ax, 0.5, 0.685, 0.5, 0.61)

    xs = [0.18, 0.5, 0.82]
    names = ["地面抓取\n2 舵机", "台阶踏步\n3 舵机", "台阶上抓取\n2 舵机"]
    for x, n in zip(xs, names):
        box(ax, x, 0.36, 0.26, 0.10, n + "\n混合动作策略", fc="#D6E9DC", fs=8)
        arrow(ax, 0.5, 0.515, x, 0.415)

    box(ax, 0.5, 0.17, 0.62, 0.09, "低层执行模块 RobotRun1/2/3\n归一化动作 → 关节目标", fc="#FAE3D9", fs=8.5)
    for x in xs:
        arrow(ax, x, 0.305, 0.5, 0.22)

    ax.text(0.5, 0.04, "门控 g∈{0,1} 与连续角度 a∈[-1,1] 由同一策略同时输出",
            ha="center", fontsize=8, color="#666")


def panel_network(ax, params):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("(b) 阶段网络：图像 + 本体感知 → 混合动作", fontsize=11)

    box(ax, 0.14, 0.80, 0.22, 0.10, "128×128 灰度图", fc="#E8E8E8", fs=8.5)
    box(ax, 0.14, 0.60, 0.22, 0.10, "3×Conv + 2×FC\n→ 100 维特征", fc="#E8E8E8", fs=8)
    arrow(ax, 0.14, 0.75, 0.14, 0.65)

    box(ax, 0.14, 0.38, 0.22, 0.10, "本体状态\n19 / 28 / 15 维", fc="#E8E8E8", fs=8.5)

    box(ax, 0.46, 0.49, 0.16, 0.42, "共享主干\nFC", fc="#DCE6F1", fs=8.5)
    arrow(ax, 0.25, 0.60, 0.38, 0.55)
    arrow(ax, 0.25, 0.38, 0.38, 0.43)

    box(ax, 0.80, 0.68, 0.22, 0.14, "门控头\n每舵机 Bernoulli\n(离散)", fc="#E8DDF0", fs=8)
    box(ax, 0.80, 0.32, 0.22, 0.14, "角度头\n每舵机 Normal\n(连续)", fc="#FAE3D9", fs=8)
    arrow(ax, 0.54, 0.62, 0.69, 0.66)
    arrow(ax, 0.54, 0.36, 0.69, 0.34)

    r = params.get("catch")
    if r:
        ax.text(0.5, 0.13,
                "参数量：带图像 %.2f M，去图像 %.3f M（图像分支占 %.1f%%）"
                % (r["params_with_image"] / 1e6, r["params_no_image"] / 1e6,
                   100 * (1 - r["params_no_image"] / max(1, r["params_with_image"]))),
                ha="center", fontsize=8.2, color="#444")
    ax.text(0.5, 0.03, "执行规则：g=1 采用新角度，g=0 复用上一周期角度",
            ha="center", fontsize=8, color="#666")


def main():
    setup()
    params = load_params()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 4.6))
    panel_framework(a1)
    panel_network(a2, params)
    fig.tight_layout()
    p = OUT / "fig_network.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("已输出", p)


if __name__ == "__main__":
    main()
