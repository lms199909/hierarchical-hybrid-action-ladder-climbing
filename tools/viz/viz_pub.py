# -*- coding: utf-8 -*-
"""生成期刊风格的图1（框架/网络）与图9（门控）。"""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import pubstyle as ps

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "figures"
LOG = ROOT / "results" / "main_hhppo" / "train" / "seed0" / "logs"
EC = "#2F2F2F"


def node(ax, x, y, text, fc="#FFFFFF", fs=6.8, bold=False):
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=3,
            linespacing=1.3, color="#111111",
            fontweight="bold" if bold else "normal",
            bbox=dict(boxstyle="round,pad=0.34", fc=fc, ec=EC, lw=0.7))


def link(ax, p1, p2, ls="-", rad=0.0, sa=7, sb=6):
    ax.annotate("", xy=p2, xytext=p1,
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=EC, ls=ls,
                                shrinkA=sa, shrinkB=sb, mutation_scale=7,
                                connectionstyle="arc3,rad=%s" % rad))


def panel_framework(ax):
    ax.set_xlim(0, 12); ax.set_ylim(0, 10); ax.axis("off")
    ps.panel_label(ax, "(a)", 0.01, 0.97)

    node(ax, 5.0, 8.9, "Webots 仿真环境（OP2 + 45° 斜梯）", fc="#EFEFEF")
    node(ax, 5.0, 7.6, "全局调度器\n阶段切换 · 姿态复位 · 失败重置")
    node(ax, 5.0, 6.1, "高层决策策略（离散 AC）\n8 维状态 → 3 类阶段")
    link(ax, (5.0, 8.9), (5.0, 7.6), sa=12, sb=12)
    link(ax, (5.0, 7.6), (5.0, 6.1), sa=12, sb=12)

    xs = [1.6, 5.0, 8.4]
    labels = ["地面抓取\n2 舵机 · 19 维", "台阶踏步\n3 舵机 · 28 维", "台阶上抓取\n2 舵机 · 15 维"]
    for x, t in zip(xs, labels):
        node(ax, x, 4.3, t + "\n混合动作策略")
    # 汇流母线：决策 → 母线 → 各阶段（避免斜箭头压住文字）
    ax.plot([5.0, 5.0], [6.1, 5.35], lw=0.7, color=EC)
    ax.plot([xs[0], xs[-1]], [5.35, 5.35], lw=0.7, color=EC)
    for x in xs:
        link(ax, (x, 5.35), (x, 4.3), sa=0, sb=12)

    node(ax, 5.0, 2.5, "低层执行模块 RobotRun1/2/3\n归一化动作 → 关节目标", fc="#F4F4F4")
    for x in xs:
        link(ax, (x, 4.3), (x, 2.5), sa=12, sb=12)

    # 反馈：右侧虚线
    ax.plot([8.45, 10.9, 10.9], [3.0, 3.0, 7.6], lw=0.7, color=EC, ls=(0, (3, 2)))
    link(ax, (10.9, 7.6), (7.05, 7.6), ls=(0, (3, 2)), sa=0, sb=10)
    ax.text(10.78, 5.3, "执行结果 / 终止标志", rotation=90, fontsize=6.0,
            va="center", ha="right", color="#555555")

    ax.text(5.0, 0.9, "每舵机同时输出门控 $g\\in\\{0,1\\}$ 与角度 $a\\in[-1,1]$；$g=0$ 复用上一周期角度",
            ha="center", fontsize=6.4, color="#333333")


def panel_network(ax, params):
    ax.set_xlim(0, 14); ax.set_ylim(0, 10); ax.axis("off")
    ps.panel_label(ax, "(b)", 0.01, 0.97)

    node(ax, 1.9, 8.4, "128×128 灰度图")
    node(ax, 1.9, 7.0, "3×Conv + 2×FC\n100 维")
    node(ax, 1.9, 5.5, "本体状态\n19 / 28 / 15")
    link(ax, (1.9, 8.4), (1.9, 7.0), sa=10, sb=10)
    link(ax, (1.9, 7.0), (1.9, 5.5), sa=10, sb=10)

    node(ax, 5.6, 7.0, "共享主干 FC", fc="#EFF3F7")
    link(ax, (1.9, 7.0), (5.6, 7.0), rad=-0.10, sa=10, sb=10)
    link(ax, (1.9, 5.5), (5.6, 7.0), rad=0.08, sa=10, sb=10)

    node(ax, 10.9, 8.2, "门控头\nBernoulli")
    node(ax, 10.9, 5.3, "角度头\nNormal")
    link(ax, (5.6, 7.0), (10.9, 8.2), rad=-0.12, sa=10, sb=14)
    link(ax, (5.6, 7.0), (10.9, 5.3), rad=0.12, sa=10, sb=14)

    node(ax, 10.9, 3.2, "执行层", fc="#EFEFEF")
    link(ax, (10.9, 8.2), (10.9, 5.3), ls=(0, (3, 2)), sa=14, sb=14)
    link(ax, (10.9, 5.3), (10.9, 3.2), sa=14, sb=10)

    if params:
        r = params
        ax.text(7.0, 1.5,
                "参数量 %.2f M（带图像） / %.3f M（去图像）\n图像分支占 %.1f%%"
                % (r["params_with_image"] / 1e6, r["params_no_image"] / 1e6,
                   100 * (1 - r["params_no_image"] / max(1, r["params_with_image"]))),
                ha="center", fontsize=6.2, color="#333333", linespacing=1.3)


def fig_network():
    params = None
    f = FIG / "param_counts.json"
    if f.exists():
        rows = json.load(open(f, encoding="utf-8"))
        params = next((r for r in rows if r["stage"] == "catch"), None)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.3),
                                 gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.06})
    panel_framework(a1)
    panel_network(a2, params)
    fig.savefig(FIG / "fig_network.png")
    plt.close(fig)
    print("已输出 fig_network.png")


def load_actions(path, keys):
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for k in keys:
        v = d.get(k)
        if isinstance(v, list) and v and isinstance(v[0], list):
            out[k] = np.asarray(v[0], dtype=float)
    return out


def held(a):
    m = np.zeros(len(a), bool)
    m[1:] = np.isclose(a[1:], a[:-1], atol=1e-9)
    return m


def roll(m, win):
    if len(m) < win:
        win = max(20, len(m) // 10)
    k = np.ones(win) / win
    return np.arange(win, len(m) + 1), np.convolve(m.astype(float), k, mode="valid")


def fig_gate():
    catch = load_actions(LOG / "catch_log_path_PPO" / "catch_log_5.json",
                         ["shoulder_actions", "arm_actions"])
    tai = load_actions(LOG / "tai_log_path_PPO" / "tai_log_2.json",
                       ["LegUpper_actions", "LegLower_actions", "Ankle_actions"])
    sh, ar = catch.get("shoulder_actions"), catch.get("arm_actions")
    tu = tai.get("LegUpper_actions")

    fig = plt.figure(figsize=(7.2, 4.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.9], hspace=0.92, wspace=0.34)

    ax = fig.add_subplot(gs[0, :])
    n = 110
    held_all = held(sh) | held(ar)
    if len(held_all) > n:
        sums = np.convolve(held_all.astype(int), np.ones(n, int), mode="valid")
        st = int(np.argmax(sums))
    else:
        st = 0
    x = np.arange(n)
    hm = held_all[st:st + n]
    for i, h in enumerate(hm):
        if h:
            ax.axvspan(i - 0.5, i + 0.5, color="#C9C9C9", alpha=0.45, lw=0)
    ax.plot(x, sh[st:st + n], color=ps.PALETTE[0], lw=0.8, label="肩关节 $a_1$")
    ax.plot(x, ar[st:st + n], color=ps.PALETTE[2], lw=0.8, label="手臂 $a_2$")
    ax.set_xlim(0, n - 1); ax.set_ylim(-1.08, 1.08)
    ax.set_xlabel("控制步"); ax.set_ylabel("归一化角度")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=3, handlelength=1.5)
    ps.soft_grid(ax, "y")
    ps.panel_label(ax, "(a)")

    ax = fig.add_subplot(gs[1, 0])
    for arr, name, c in ((sh, "地面抓取", ps.PALETTE[0]), (tu, "台阶踏步", ps.PALETTE[1])):
        if arr is None:
            continue
        xs, ys = roll(held(arr), 2000)
        ax.plot(xs, 100 * ys, color=c, lw=0.9, label=name)
    ax.set_xlabel("训练步数"); ax.set_ylabel("门控关闭比例 (%)")
    ax.legend(loc="upper right", handlelength=1.5)
    ps.soft_grid(ax, "y")
    ps.panel_label(ax, "(b)")

    ax = fig.add_subplot(gs[1, 1])
    bins = np.linspace(0, 1, 33)
    for arr, name, c in ((sh, "地面抓取", ps.PALETTE[0]), (tu, "台阶踏步", ps.PALETTE[1])):
        if arr is None:
            continue
        d = np.abs(np.diff(arr)); d = d[d > 1e-9]
        ax.hist(d, bins=bins, histtype="step", lw=0.9, color=c, label=name)
    ax.set_yscale("log")
    ax.set_xlabel("角度增量 $|\\Delta a|$"); ax.set_ylabel("步数")
    ax.legend(loc="upper right", handlelength=1.5)
    ps.soft_grid(ax, "y")
    ps.panel_label(ax, "(c)")

    fig.savefig(FIG / "fig_gate.png")
    plt.close(fig)
    print("已输出 fig_gate.png")


if __name__ == "__main__":
    ps.apply()
    fig_network()
    fig_gate()
