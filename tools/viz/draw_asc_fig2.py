# -*- coding: utf-8 -*-
"""Figure 2 v3：更丰富的动作空间图（3 面板，ASC-style）
(a) 三种动作空间表示（连续 / 全局门控 / 逐舵机门控）
(b) 逐舵机门控的布尔格（m=3 立方体，2^m 个刷新模式）
(c) 从策略头到 2m 端口的采样流程
(d) 刷新舵机数 k 的模式数分布 C(m,k)
画布宽 6.5 in，插入后字号仍 >= 6 pt。
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle

ROOT = Path(__file__).resolve().parents[2]
EN = ROOT / "figures_en"
CN = ROOT / "figures"

NAVY = "#1F3E6E"
BLUE = "#3B6FA8"
OLIVE = "#6E7318"
PURPLE = "#5B3E8C"
GREY = "#4A4A5A"
RED = "#A84A2A"

BASE = 6.8
SMALL = 6.2
PANEL = 8.8
KCOL = ["#FFFFFF", "#D6E4F5", "#8FB4DC", "#2F5D93"]


def box(ax, x0, y0, x1, y1, text, fc, ec, fs=BASE, lw=0.8, ls="-", bold=False):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0.3,rounding_size=1.0",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center",
            fontsize=fs, color="#1A1A1A", zorder=3, linespacing=1.3,
            fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, color="#33415C", lw=0.8, ls="-", ms=5.5):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                                mutation_scale=ms, shrinkA=0, shrinkB=0), zorder=4)


def ports(ax, y, gates, angles, x0, step=7.0):
    for i in range(gates):
        ax.add_patch(Rectangle((x0 + i * step, y + 1.2), 3.0, 3.0, fc="#3B6FA8", ec=BLUE, lw=0.5, zorder=5))
        lab = "$g$" if gates == 1 else "$g_%d$" % (i + 1)
        ax.text(x0 + i * step + 1.5, y + 6.2, lab, ha="center", va="center", fontsize=SMALL, color=BLUE, zorder=6)
    for i in range(angles):
        ax.add_patch(Circle((x0 + i * step + 1.5, y - 2.3), 1.45, fc="#FBEAE5", ec=RED, lw=0.5, zorder=5))
        ax.text(x0 + i * step + 1.5, y - 2.3, "$a_{%d}$" % (i + 1), ha="center", va="center",
                fontsize=SMALL, color="#1A1A1A", zorder=6)


def fig_actions(lang="en", out_dir=None):
    cn = lang == "cn"
    plt.rcParams["font.family"] = "Microsoft YaHei" if cn else "Arial"
    if cn:
        plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["mathtext.fontset"] = "dejavusans"

    fig = plt.figure(figsize=(6.5, 4.10), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 114)
    ax.axis("off")

    T = dict(
        a="(a) Action-space representations" if not cn else "(a) 三类动作空间表示",
        b="(b) Gate-pattern lattice ($m=3$)" if not cn else "(b) 门控模式格（$m=3$）",
        c="(c) From policy heads to the 2m ports" if not cn else "(c) 由策略头到 2m 个端口",
        d="(d) Patterns by refreshed servos" if not cn else "(d) 按刷新舵机数的模式分布",
        c1="(i) Continuous" if not cn else "(i) 纯连续",
        c2="(ii) Global gate" if not cn else "(ii) 全局门控",
        c3="(iii) Per-servo" if not cn else "(iii) 逐舵机",
        l1="gate bit $g\\in\\{0,1\\}$" if not cn else "门控位 $g\\in\\{0,1\\}$",
        l2="angle $a\\in[-1,1]$" if not cn else "角度 $a\\in[-1,1]$",
        m3="example: $m=3$" if not cn else "示例 $m=3$",
        s1="m angles" if not cn else "m 个角度",
        s2="1 gate + m angles" if not cn else "1 个门控 + m 个角度",
        s3="m gates + m angles" if not cn else "m 个门控 + m 个角度",
        d1="$a\\in[-1,1]^m$" if not cn else "$a\\in[-1,1]^m$",
        dd1="dim $m$" if not cn else "维度 $m$",
        d2="$g\\in\\{0,1\\}$" if not cn else "$g\\in\\{0,1\\}$",
        dd2="dim $m+1$" if not cn else "维度 $m+1$",
        d3="$g\\in\\{0,1\\}^m$" if not cn else "$g\\in\\{0,1\\}^m$",
        dd3="dim $2m$" if not cn else "维度 $2m$",
        cube_per="per-servo:\nany of $2^m$ patterns" if not cn
                 else "逐舵机：\n任意 $2^m$ 种模式",
        cube_glob="global gate:\nonly 000, 111" if not cn else "全局门控：\n仅 000、111",
        cube_cont="continuous:\nfixed at 111" if not cn else "纯连续：\n固定在 111",
        kleg="shade: refreshed servos $k$" if not cn else "深浅：刷新舵机数 $k$",
        g1="gate head\n$m\\times2$ logits" if not cn else "门控头\n$m\\times2$ 个 logit",
        g2="per servo\n$p_i=\\sigma(\\Delta l_i)$" if not cn else "每个舵机\n$p_i=\\sigma(\\Delta l_i)$",
        g3="sample\n$g_i\\in\\{0,1\\}$" if not cn else "采样\n$g_i\\in\\{0,1\\}$",
        a1="angle head\n$m$ means, $m$ stds" if not cn else "角度头\n$m$ 个均值、$m$ 个标准差",
        a2="normal\n$a_i\\sim\\mathcal{N}(\\mu_i,\\sigma_i)$" if not cn else "正态采样\n$a_i\\sim\\mathcal{N}(\\mu_i,\\sigma_i)$",
        a3="tanh + clip\n$a_i\\in[-1,1]$" if not cn else "tanh + 截断\n$a_i\\in[-1,1]$",
        act="action vector $(g_1,\\ldots,g_m;\\ a_1,\\ldots,a_m)$, dimension $2m$" if not cn
            else "动作向量 $(g_1,\\ldots,g_m;\\ a_1,\\ldots,a_m)$，维度 $2m$",
        gx="refreshed servos $k$" if not cn else "刷新舵机数 $k$",
        gy="number of patterns" if not cn else "模式数",
        lm2="$m=2$" if not cn else "$m=2$",
        lm3="$m=3$" if not cn else "$m=3$",
    )

    # ---------------- (a) ----------------
    ax.text(4, 111.2, T["a"], fontsize=PANEL, fontweight="bold", color=NAVY)
    # legend
    ax.add_patch(Rectangle((4, 104.6), 2.2, 2.2, fc="#3B6FA8", ec=BLUE, lw=0.5, zorder=5))
    ax.text(7.0, 105.7, T["l1"], fontsize=SMALL, va="center", zorder=6)
    ax.add_patch(Circle((35.0, 105.7), 1.3, fc="#FBEAE5", ec=RED, lw=0.5, zorder=5))
    ax.text(37.6, 105.7, T["l2"], fontsize=SMALL, va="center", zorder=6)
    ax.text(88, 105.7, T["m3"], fontsize=SMALL, ha="right", va="center", color=GREY, zorder=6)

    ax.text(6, 98.0, T["c1"], fontsize=SMALL + 0.2, fontweight="bold", color=NAVY)
    ax.text(33, 98.0, T["c2"], fontsize=SMALL + 0.2, fontweight="bold", color=NAVY)
    ax.text(63, 98.0, T["c3"], fontsize=SMALL + 0.2, fontweight="bold", color=BLUE)
    ports(ax, 84, 0, 3, 8)
    ports(ax, 84, 1, 3, 35)
    ports(ax, 84, 3, 3, 65)
    ax.text(8, 72.5, T["s1"], fontsize=SMALL - 0.2, color="#333333")
    ax.text(8, 67.0, T["d1"], fontsize=SMALL - 0.2, color=GREY)
    ax.text(8, 61.5, T["dd1"], fontsize=SMALL - 0.2, color=GREY)
    ax.text(35, 72.5, T["s2"], fontsize=SMALL - 0.2, color="#333333")
    ax.text(35, 67.0, T["d2"], fontsize=SMALL - 0.2, color=GREY)
    ax.text(35, 61.5, T["dd2"], fontsize=SMALL - 0.2, color=GREY)
    ax.text(65, 72.5, T["s3"], fontsize=SMALL - 0.2, color="#333333")
    ax.text(65, 67.0, T["d3"], fontsize=SMALL - 0.2, color=GREY)
    ax.text(65, 61.5, T["dd3"], fontsize=SMALL - 0.2, color=GREY)

    # ---------------- (b) ----------------
    ax.text(94, 111.2, T["b"], fontsize=PANEL, fontweight="bold", color=NAVY)
    O = (110.0, 66.0)
    e1 = (20.0, 0.0)
    e2 = (10.0, 10.0)
    e3 = (0.0, 20.0)
    verts = {}
    for b1 in (0, 1):
        for b2 in (0, 1):
            for b3 in (0, 1):
                x = O[0] + b1 * e1[0] + b2 * e2[0] + b3 * e3[0]
                y = O[1] + b1 * e1[1] + b2 * e2[1] + b3 * e3[1]
                verts[(b1, b2, b3)] = (x, y)
    edges = []
    for b1 in (0, 1):
        for b2 in (0, 1):
            for b3 in (0, 1):
                for dim in range(3):
                    if (b1, b2, b3)[dim] == 0:
                        nb = [b1, b2, b3]
                        nb[dim] = 1
                        edges.append(((b1, b2, b3), tuple(nb)))
    for u, v in edges:
        x0, y0 = verts[u]
        x1, y1 = verts[v]
        ax.plot([x0, x1], [y0, y1], color="#7F8FA6", lw=0.7, zorder=1)
    # body diagonal 000-111 (global gate)
    ax.plot([verts[(0, 0, 0)][0], verts[(1, 1, 1)][0]],
            [verts[(0, 0, 0)][1], verts[(1, 1, 1)][1]],
            color=RED, lw=1.1, ls="--", zorder=2)
    for (b1, b2, b3), (x, y) in verts.items():
        k = b1 + b2 + b3
        fc = KCOL[k]
        ec = "#1A1A1A" if k in (0, 1) else "#FFFFFF"
        ax.add_patch(Circle((x, y), 1.7, fc=fc, ec=NAVY, lw=0.7, zorder=5))
        lab = "%d%d%d" % (b1, b2, b3)
        dx = 0.0 if b2 == 1 else 0.0
        ax.text(x, y - 4.0 if b3 == 0 else y + 4.0, lab, ha="center", va="center",
                fontsize=SMALL - 0.2, color="#1A1A1A", zorder=6)
    # annotation
    ax.text(146, 95.0, T["cube_per"], fontsize=SMALL - 0.3, va="top", ha="left", color="#1A1A1A", linespacing=1.35)
    ax.text(146, 83.0, T["cube_glob"], fontsize=SMALL - 0.3, va="top", ha="left", color=RED, linespacing=1.35)
    ax.text(146, 76.5, T["cube_cont"], fontsize=SMALL - 0.3, va="top", ha="left", color=BLUE, linespacing=1.35)
    ax.text(146, 66.0, T["kleg"], fontsize=SMALL - 0.9, va="top", ha="left", color=GREY, linespacing=1.3)
    # shade legend
    for i in range(4):
        ax.add_patch(Rectangle((146 + i * 6.0, 60.8), 2.4, 2.4, fc=KCOL[i], ec=NAVY, lw=0.4, zorder=5))
        ax.text(147.2 + i * 6.0, 59.6, str(i), ha="center", va="center", fontsize=SMALL - 0.8, color="#333333")

    # ---------------- (c) ----------------
    ax.text(4, 51.0, T["c"], fontsize=PANEL, fontweight="bold", color=NAVY)
    box(ax, 12, 30, 60, 45, T["g1"], "#EDE7F5", PURPLE, fs=SMALL)
    box(ax, 66, 30, 114, 45, T["g2"], "#EDE7F5", PURPLE, fs=SMALL)
    box(ax, 120, 30, 168, 45, T["g3"], "#EDE7F5", PURPLE, fs=SMALL)
    arrow(ax, 60, 37.5, 66, 37.5)
    arrow(ax, 114, 37.5, 120, 37.5)
    box(ax, 12, 9, 60, 24, T["a1"], "#DCE9F7", BLUE, fs=SMALL)
    box(ax, 66, 9, 114, 24, T["a2"], "#DCE9F7", BLUE, fs=SMALL)
    box(ax, 120, 9, 168, 24, T["a3"], "#DCE9F7", BLUE, fs=SMALL)
    arrow(ax, 60, 16.5, 66, 16.5)
    arrow(ax, 114, 16.5, 120, 16.5)
    ax.text(90, 3.6, T["act"], ha="center", va="center", fontsize=SMALL - 0.2, color="#1A1A1A")

    fig.savefig(Path(out_dir) / "fig_actions.png", dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    fig.savefig(Path(out_dir) / "fig_actions.pdf", bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)
    print("saved:", Path(out_dir) / "fig_actions.pdf")


if __name__ == "__main__":
    fig_actions("en", EN)
