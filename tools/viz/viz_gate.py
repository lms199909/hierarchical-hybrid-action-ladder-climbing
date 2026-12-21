# -*- coding: utf-8 -*-
"""门控行为可视化（支撑 E6：门控是多阶连续攀爬的必要条件）。

数据来自训练日志里的执行动作序列：相邻两步角度完全相同，说明该步门控关闭
（复用了上一周期角度），据此反推门控状态。

用法:
    python tools/viz/viz_gate.py
输出: figures/fig_gate.png
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "results" / "main_hhppo" / "train" / "seed0" / "logs"
OUT = ROOT / "figures"


def setup():
    for n in ("msyh.ttc", "simhei.ttf", "simsun.ttc"):
        p = Path(r"C:\Windows\Fonts") / n
        if p.exists():
            font_manager.fontManager.addfont(str(p))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(p)).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def load_series(path, keys):
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for k in keys:
        v = d.get(k)
        if isinstance(v, list) and v and isinstance(v[0], list):
            out[k] = np.asarray(v[0], dtype=float)
    return out


def held_mask(a, atol=1e-9):
    m = np.zeros(len(a), dtype=bool)
    m[1:] = np.isclose(a[1:], a[:-1], atol=atol)
    return m


def rolling_rate(mask, win=2000):
    if len(mask) < win:
        win = max(20, len(mask) // 10)
    k = np.ones(win) / win
    return np.arange(win, len(mask) + 1), np.convolve(mask.astype(float), k, mode="valid")


def main():
    setup()
    catch = load_series(LOG / "catch_log_path_PPO" / "catch_log_5.json",
                        ["shoulder_actions", "arm_actions"])
    tai = load_series(LOG / "tai_log_path_PPO" / "tai_log_2.json",
                      ["LegUpper_actions", "LegLower_actions", "Ankle_actions"])
    if not catch and not tai:
        print("缺少日志")
        return

    fig = plt.figure(figsize=(11.2, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.62, wspace=0.26)

    # (a) 抓取阶段前 260 步的两路舵机角度 + 门控关闭阴影
    ax = fig.add_subplot(gs[0, :])
    sh = catch.get("shoulder_actions")
    ar = catch.get("arm_actions")
    if sh is not None:
        n = 120
        held_all = held_mask(sh) | held_mask(ar)
        # 找一个门控关闭比例最高的 120 步窗口，作为代表性片段
        if len(held_all) > n:
            sums = np.convolve(held_all.astype(int), np.ones(n, dtype=int), mode="valid")
            start = int(np.argmax(sums))
        else:
            start = 0
        x = np.arange(n)
        held = held_mask(sh)[start:start + n]
        anyheld = held_all[start:start + n]
        sh_w = sh[start:start + n]
        ar_w = ar[start:start + n]
        ax.fill_between(x, -1.05, 1.05, where=anyheld, color="#C0504D", alpha=0.13,
                        step="mid", label="门控关闭（复用上一步角度）")
        ax.plot(x, sh_w, lw=1.4, color="#2F5D8A", label="肩关节角度 $a_1$")
        ax.plot(x, ar_w, lw=1.4, color="#3E7A4E", label="手臂角度 $a_2$")
        ax.set_xlim(0, n)
        ax.set_ylim(-1.08, 1.08)
        ax.set_xlabel("控制步")
        ax.set_ylabel("归一化角度")
        rate = 100 * anyheld.mean()
        ax.set_title("(a) 地面抓取阶段混合动作序列（第 %d–%d 步，门控关闭 %.1f%%）"
                     % (start, start + n, rate), fontsize=10.5)
        ax.legend(frameon=False, fontsize=8.5, loc="upper center",
                  bbox_to_anchor=(0.5, -0.30), ncol=3)
        ax.grid(alpha=0.3, ls="--")

    # (b) 门控关闭率随训练推进
    ax = fig.add_subplot(gs[1, 0])
    for name, arr, color in (("地面抓取", sh, "#2F5D8A"),
                             ("台阶踏步", tai.get("LegUpper_actions"), "#9E2B25")):
        if arr is None:
            continue
        m = held_mask(arr)
        xs, ys = rolling_rate(m, 2000)
        ax.plot(xs, 100 * ys, lw=1.5, color=color, label=name)
    ax.set_xlabel("训练步数")
    ax.set_ylabel("门控关闭比例（%）")
    ax.set_title("(b) 门控关闭比例随训练变化（2000 步窗口）", fontsize=10.5)
    ax.grid(alpha=0.3, ls="--")
    ax.legend(frameon=False, fontsize=8.5)

    # (c) 角度增量分布
    ax = fig.add_subplot(gs[1, 1])
    deltas = []
    for arr in (sh, tai.get("LegUpper_actions")):
        if arr is None:
            continue
        d = np.abs(np.diff(arr))
        deltas.append(d[d > 1e-9])
    if deltas:
        bins = np.linspace(0, 1.0, 41)
        ax.hist(deltas, bins=bins, density=False, stacked=False,
                color=["#2F5D8A", "#9E2B25"][:len(deltas)],
                alpha=0.65, label=["地面抓取", "台阶踏步"][:len(deltas)])
        ax.set_yscale("log")
        ax.set_xlabel("门控开启时的角度增量 $|\\Delta a|$")
        ax.set_ylabel("步数（对数）")
        ax.set_title("(c) 更新步的角度增量分布", fontsize=10.5)
        ax.legend(frameon=False, fontsize=8.5)
        ax.grid(alpha=0.3, ls="--")

    p = OUT / "fig_gate.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("已输出", p)
    if sh is not None:
        print("  抓取门控关闭比例: %.1f%%（%d 步）" % (100 * held_mask(sh).mean(), len(sh)))
    if tai.get("LegUpper_actions") is not None:
        a = tai["LegUpper_actions"]
        print("  踏步门控关闭比例: %.1f%%（%d 步）" % (100 * held_mask(a).mean(), len(a)))


if __name__ == "__main__":
    main()
