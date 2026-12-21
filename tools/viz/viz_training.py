# -*- coding: utf-8 -*-
"""训练过程可视化：每个阶段的回报、成功率与损失曲线。

用法:
    python tools/viz/viz_training.py                # 全部阶段
    python tools/viz/viz_training.py --stage catch  # 单个阶段
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "results" / "main_hhppo" / "train" / "seed0" / "logs"
OUT = ROOT / "figures"

STAGES = {
    "decision": ("高层决策", "decision_log_path_PPO"),
    "catch": ("平地抓取", "catch_log_path_PPO"),
    "tai": ("台阶踏步", "tai_log_path_PPO"),
    "upper": ("台阶上抓取", "upper_log_path_PPO"),
}
COLORS = {"decision": "#5B4B8A", "catch": "#2F5D8A", "tai": "#9E2B25", "upper": "#3E7A4E"}


def setup_font():
    for n in ("msyh.ttc", "simhei.ttf", "simsun.ttc"):
        p = Path(r"C:\Windows\Fonts") / n
        if p.exists():
            font_manager.fontManager.addfont(str(p))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(p)).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def latest_log(stage: str):
    """默认取数据量最大的日志（主实验的完整训练），可用 --file 覆盖。"""
    d = TRAIN / STAGES[stage][1]
    files = list(d.glob("*.json"))
    if not files:
        return None
    return max(files, key=lambda p: p.stat().st_size)


def rolling(x, w=100):
    if len(x) < w:
        return np.array(x, dtype=float)
    k = np.ones(w) / w
    return np.convolve(np.asarray(x, dtype=float), k, mode="valid")


def load(stage: str, forced: str = None):
    p = Path(forced) if forced else latest_log(stage)
    if p is None:
        return None, None
    return json.load(open(p, encoding="utf-8")), p


def loss_keys(data):
    keys = [k for k in data if k.startswith("loss") and isinstance(data[k], list) and data[k]]
    # 只保留标量列表
    out = []
    for k in keys:
        v = data[k]
        if isinstance(v[0], (int, float)):
            out.append(k)
    return out


def plot_stage(stage: str, save_dir: Path, forced: str = None):
    data, path = load(stage, forced)
    if data is None:
        print(f"  [{stage}] 无日志")
        return
    name = STAGES[stage][0]
    ret = [float(x) for x in data.get("return_all", [])]
    goal = [int(x) for x in data.get("goal", [])]
    if stage == "decision":
        if not ret and data.get("decision_reward"):
            ret = [float(x) for x in data["decision_reward"]]
        if not goal and data.get("decision_reward"):
            goal = [1 if float(x) > 0 else 0 for x in data["decision_reward"]]
    lk = loss_keys(data)
    if not ret and not lk:
        print(f"  [{stage}] 无可用数据")
        return

    n_panels = 3 if ret and goal and lk else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(4.2 * n_panels, 3.6))
    if n_panels == 1:
        axes = [axes]
    ax = axes[0]

    if ret:
        r = np.array(ret, dtype=float)
        w = 100 if len(r) >= 200 else max(10, len(r) // 10)
        if len(r) >= w:
            ma = rolling(r, w)
            sd = np.array([r[i:i + w].std() for i in range(len(r) - w + 1)])
            xs = np.arange(w, len(r) + 1)
            ax.fill_between(xs, ma - sd, ma + sd, color=COLORS[stage], alpha=0.18,
                            label="±1σ")
            ax.plot(xs, ma, color=COLORS[stage], lw=1.4, label=f"滑动平均({w})")
        else:
            ax.plot(r, color=COLORS[stage], lw=1.0)
        ax.set_xlabel("回合"); ax.set_ylabel("回合回报")
        ax.set_title(f"{name}：回报")
        ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3, ls="--")

    if goal:
        ax = axes[1]
        win = max(50, len(goal) // 40)
        g = np.array(goal, dtype=float)
        if len(g) >= win:
            rate = np.convolve(g, np.ones(win) / win, mode="valid")
            ax.plot(np.arange(win, len(g) + 1), rate, color="#C0504D", lw=1.6)
            ax.axhline(g.mean(), color="#555", ls="--", lw=1, label=f"总体 {g.mean():.3f}")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("回合"); ax.set_ylabel("成功率")
        ax.set_title(f"{name}：训练成功率（{win} 回合窗口）")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.3, ls="--")

    if lk and n_panels == 3:
        ax = axes[2]
        for i, k in enumerate(lk[:4]):
            v = np.array(data[k], dtype=float)
            label = k.replace("loss_hppo_catch_", "").replace("loss_hppo_", "").replace("loss_", "")
            if len(v) >= 20:
                ax.plot(np.arange(20, len(v) + 1), rolling(v, 20), lw=1.3, label=label)
            else:
                ax.plot(v, lw=1.1, label=label)
        ax.set_xlabel("更新次数"); ax.set_ylabel("损失")
        ax.set_title(f"{name}：损失")
        ax.legend(frameon=False, fontsize=7.5)
        ax.grid(alpha=0.3, ls="--")

    fig.tight_layout()
    out = save_dir / f"train_viz_{stage}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [{stage}] -> {out.name}  (日志 {path.name}, 回合数 {len(ret)}, 损失序列 {len(data.get(lk[0], [])) if lk else 0})")


def plot_overview(save_dir: Path):
    """四阶段成功率同图对比。"""
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    any_data = False
    for stage in STAGES:
        data, _ = load(stage)
        if not data or not data.get("goal"):
            continue
        g = np.array([float(x) for x in data["goal"]])
        win = max(50, len(g) // 40)
        if len(g) < win:
            continue
        rate = np.convolve(g, np.ones(win) / win, mode="valid")
        ax.plot(np.arange(win, len(g) + 1), rate, lw=1.5, color=COLORS[stage],
                label=f"{STAGES[stage][0]}（n={len(g)}）")
        any_data = True
    if not any_data:
        plt.close(fig)
        return
    ax.set_xlabel("训练回合"); ax.set_ylabel("训练成功率")
    ax.set_ylim(-0.03, 1.03); ax.grid(alpha=0.3, ls="--")
    ax.legend(frameon=False, fontsize=8.5, ncol=2)
    ax.set_title("四阶段训练成功率对比")
    fig.tight_layout()
    out = save_dir / "train_viz_overview.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  总览 -> {out.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--file", default=None, help="指定日志文件（默认取数据量最大的）")
    args = ap.parse_args()
    setup_font()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stages = list(STAGES) if args.stage == "all" else [args.stage]
    for s in stages:
        plot_stage(s, out, args.file)
    if args.stage == "all":
        plot_overview(out)


if __name__ == "__main__":
    main()
