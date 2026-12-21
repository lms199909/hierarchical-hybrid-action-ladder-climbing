# -*- coding: utf-8 -*-
"""训练实时监控：每隔 N 秒重画一次当前训练日志的曲线，输出到 figures/live_<stage>.png。

用法（训练进行中运行）:
    python tools/viz/viz_live.py                 # 自动跟随最近修改的日志，30 秒刷新
    python tools/viz/viz_live.py --interval 15
    python tools/viz/viz_live.py --once          # 只画一次
"""
import argparse
import json
import time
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


def setup():
    for n in ("msyh.ttc", "simhei.ttf", "simsun.ttc"):
        p = Path(r"C:\Windows\Fonts") / n
        if p.exists():
            font_manager.fontManager.addfont(str(p))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(p)).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def newest_logs():
    """每个阶段取最近修改的日志（训练中即当前日志）。"""
    out = {}
    for stage, (_, sub) in STAGES.items():
        d = TRAIN / sub
        files = list(d.glob("*.json")) if d.exists() else []
        if files:
            out[stage] = max(files, key=lambda p: p.stat().st_mtime)
    return out


def rolling(x, w):
    if len(x) < w:
        return np.array([], dtype=float), np.array([], dtype=float)
    k = np.ones(w) / w
    return np.arange(w, len(x) + 1), np.convolve(np.asarray(x, float), k, mode="valid")


def draw(logs, save_dir: Path):
    stages = [s for s in logs if logs[s] and logs[s].exists()]
    if not stages:
        print("没有找到训练日志")
        return None
    fig, axes = plt.subplots(len(stages), 1, figsize=(8.2, 2.5 * len(stages)), squeeze=False)
    for ax, stage in zip(axes[:, 0], stages):
        data = json.load(open(logs[stage], encoding="utf-8"))
        ret = [float(x) for x in data.get("return_all", [])]
        goal = [1 if float(x) > 0 else 0 for x in data.get("goal", [])]
        if stage == "decision" and not ret:
            ret = [float(x) for x in data.get("decision_reward", [])]
            goal = [1 if v > 0 else 0 for v in ret]

        if ret:
            w = 100 if len(ret) >= 200 else max(10, len(ret) // 10)
            xs, ma = rolling(ret, w)
            if len(xs):
                ax.plot(xs, ma, color="#2F5D8A", lw=1.4, label=f"回报（{w} 回合均值）")
        ax2 = ax.twinx()
        if goal:
            w = 100 if len(goal) >= 200 else max(10, len(goal) // 10)
            xs, ma = rolling(goal, w)
            if len(xs):
                ax2.plot(xs, ma, color="#C0504D", lw=1.3, ls="--", label="成功率")
            ax2.set_ylim(-0.03, 1.03)
            ax2.set_ylabel("成功率", color="#C0504D")
        ax.set_title(f"{STAGES[stage][0]}　样本 {len(ret)}　{logs[stage].name}", fontsize=10)
        ax.set_ylabel("回合回报", color="#2F5D8A")
        ax.grid(alpha=0.3, ls="--")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    p = save_dir / "live_training.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=30)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    setup()
    OUT.mkdir(parents=True, exist_ok=True)
    while True:
        logs = newest_logs()
        t0 = time.time()
        p = draw(logs, OUT)
        if p:
            print(f"[{time.strftime('%H:%M:%S')}] 已刷新 {p.name}（耗时 {time.time()-t0:.1f}s）")
        if args.once:
            break
        time.sleep(max(5, args.interval))


if __name__ == "__main__":
    main()
