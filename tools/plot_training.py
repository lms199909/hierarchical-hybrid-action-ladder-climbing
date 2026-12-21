"""训练日志绘图：从 results/ 下的厂商日志直接出图。

用法::

    python tools/plot_training.py
    python tools/plot_training.py --run-dir results/main_hhppo/train/seed0 --window 20

输出（默认写到 figures/）::

    fig_reward.png      四阶段回合回报（滑动平均 + 原始散点）
    fig_success.png     四阶段成功率（goal 的滑动平均）
    fig_loss.png        各阶段损失
    fig_decision.png    决策阶段：准确率 / 奖励
    fig_overview.png    一张总览（2×2）

说明
----
* 同一阶段可能有多个日志文件（中途重启会产生 ``catch_log_1..3``），
  脚本按 ``start time`` 取**最新**的一份，且跳过记录数 < 5 的残片；
* 训练在跑时日志在增长，本脚本只对"当前看到的"数据快照出图；
* 平均窗口默认 20，可用 ``--window`` 调整；窗口小于 5 时不做平滑。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------- 中文字体
def _setup_font() -> bool:
    from matplotlib import font_manager

    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Zen Hei"]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return True
    plt.rcParams["axes.unicode_minus"] = False
    return False


HAS_CJK = _setup_font()


def T(zh: str, en: str) -> str:
    """有中文字体用中文，否则退回英文，避免出现一排方块。"""
    return zh if HAS_CJK else en


STAGES = [
    ("decision", "决策", "decision"),
    ("catch", "平地抓取", "ground grasp"),
    ("tai", "踩踏", "rung stepping"),
    ("upper", "梯级上抓取", "upper grasp"),
]


# --------------------------------------------------------------------- 读日志
def _start_time(d: Dict) -> str:
    return str(d.get("start time", ""))


def latest_log(log_root: Path, dir_name: str) -> Optional[Path]:
    """取该阶段最新的一份有效日志（记录数 >= 5）。"""
    cands: List[Path] = sorted((log_root / dir_name).glob("*.json"))
    best, best_key = None, None
    for p in cands:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        n = max((len(v) for k, v in d.items() if isinstance(v, list) and k in
                 ("return_all", "goal", "decision_accuracy", "loss")), default=0)
        if n < 5:
            continue
        key = (_start_time(d), p.stat().st_mtime)
        if best_key is None or key > best_key:
            best, best_key = p, key
    return best


def series(d: Dict, key: str) -> List[float]:
    out = []
    for v in d.get(key) or []:
        if isinstance(v, (int, float)):
            out.append(float(v))
        elif isinstance(v, list) and v and isinstance(v[0], (int, float)):
            out.append(float(v[0]))
    return out


def smooth(vals: List[float], window: int) -> List[float]:
    if window < 5 or len(vals) < window:
        return list(vals)
    out, acc = [], 0.0
    for i, v in enumerate(vals):
        acc += v
        if i >= window:
            acc -= vals[i - window]
        out.append(acc / min(i + 1, window))
    return out


def rolling_rate(goals: List[float], window: int) -> List[float]:
    return smooth(goals, max(window, 10))


# --------------------------------------------------------------------- 绘图
def plot_reward(stage_data: Dict[str, Dict], window: int, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, (key, zh, en) in zip(axes.ravel(), STAGES):
        d = stage_data.get(key)
        ax.set_title(T(zh, en), fontsize=11)
        if not d or not d.get("return"):
            ax.text(0.5, 0.5, T("暂无数据", "no data"), ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        r = d["return"]
        xs = list(range(1, len(r) + 1))
        is_decision = d.get("kind") == "decision"
        ax.plot(xs, r, color="#bcd0e5", linewidth=0.8, label=T("原始", "raw"))
        ax.plot(xs, smooth(r, window), color="#1f5fa8", linewidth=1.6,
                label=T("滑动平均(%d)" % window, "MA(%d)" % window))
        ax.set_xlabel(T("决策次数" if is_decision else "回合", "step" if is_decision else "episode"), fontsize=9)
        ax.set_ylabel(T("决策奖励" if is_decision else "回合回报", "reward" if is_decision else "return"), fontsize=9)
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(fontsize=8, loc="best")
    fig.suptitle(T("四阶段训练回报（当前日志快照）", "Training return per stage (snapshot)"), fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_success(stage_data: Dict[str, Dict], window: int, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, (key, zh, en) in zip(axes.ravel(), STAGES):
        d = stage_data.get(key)
        ax.set_title(T(zh, en), fontsize=11)

        if d and d.get("kind") == "decision":
            acc = d.get("accuracy") or []
            if acc:
                ax.plot(range(1, len(acc) + 1), acc, color="#2e7d32", linewidth=1.8,
                        label=T("累计准确率", "cumulative accuracy"))
                ax.set_ylim(-0.05, 1.05)
                ax.set_xlabel(T("决策次数", "step"), fontsize=9)
                ax.set_ylabel(T("准确率", "accuracy"), fontsize=9)
                ax.grid(alpha=0.3, linestyle="--")
                ax.legend(fontsize=8, loc="best")
                continue

        if not d or not d.get("goal"):
            ax.text(0.5, 0.5, T("暂无数据", "no data"), ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        g = d["goal"]
        xs = list(range(1, len(g) + 1))
        ax.scatter(xs, g, s=6, color="#c8d8c8", alpha=0.6, label=T("单回合", "per-episode"))
        ax.plot(xs, rolling_rate(g, window), color="#2e7d32", linewidth=1.8,
                label=T("成功率(窗口%d)" % max(window, 10), "rate(win %d)" % max(window, 10)))
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel(T("回合", "episode"), fontsize=9)
        ax.set_ylabel(T("成功 = 1", "success"), fontsize=9)
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(fontsize=8, loc="best")
    fig.suptitle(T("四阶段训练成功率（goal 滑动平均）", "Training success rate per stage"), fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_loss(stage_data: Dict[str, Dict], out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, (key, zh, en) in zip(axes.ravel(), STAGES):
        d = stage_data.get(key)
        ax.set_title(T(zh, en), fontsize=11)
        losses = (d or {}).get("losses") or {}
        if not losses:
            ax.text(0.5, 0.5, T("暂无数据", "no data"), ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        for name, vals in losses.items():
            if not vals:
                continue
            ax.plot(range(1, len(vals) + 1), vals, linewidth=1.2, label=name)
        ax.set_xlabel(T("更新次数", "update"), fontsize=9)
        ax.set_ylabel(T("损失", "loss"), fontsize=9)
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(fontsize=7, loc="best")
    fig.suptitle(T("各阶段损失曲线", "Loss per stage"), fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_decision(d: Dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    acc = d.get("accuracy") or []
    rew = d.get("decision_reward") or []
    if acc:
        axes[0].plot(range(1, len(acc) + 1), acc, color="#6a1b9a", linewidth=1.4)
        axes[0].set_ylim(0, 1.02)
        axes[0].set_title(T("累计决策准确率", "cumulative accuracy"), fontsize=11)
    else:
        axes[0].set_title(T("累计决策准确率（无数据）", "accuracy (no data)"), fontsize=11)
    if rew:
        axes[1].plot(range(1, len(rew) + 1), rew, color="#c62828", linewidth=0.8, alpha=0.5)
        axes[1].plot(range(1, len(rew) + 1), smooth(rew, 20), color="#8e0000", linewidth=1.6)
        axes[1].set_title(T("决策奖励（±10，红线为滑动平均）", "decision reward (+/-10, MA in red)"), fontsize=11)
    else:
        axes[1].set_title(T("决策奖励（无数据）", "reward (no data)"), fontsize=11)
    for ax in axes:
        ax.set_xlabel(T("决策次数", "step"), fontsize=9)
        ax.grid(alpha=0.3, linestyle="--")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------- 主流程
def load_stage_data(run_dir: Path, window: int) -> Dict[str, Dict]:
    log_root = run_dir / "logs"
    data: Dict[str, Dict] = {}
    for key, _, _ in STAGES:
        dir_name = {"decision": "decision_log_path_PPO", "catch": "catch_log_path_PPO",
                    "tai": "tai_log_path_PPO", "upper": "upper_log_path_PPO"}[key]
        p = latest_log(log_root, dir_name)
        if p is None:
            data[key] = {}
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        entry = {"path": p, "return": series(d, "return_all"), "goal": series(d, "goal")}
        if key == "decision":
            # 决策阶段没有"回合回报"，用每步决策奖励 / 累计准确率代替
            entry["kind"] = "decision"
            entry["return"] = series(d, "decision_reward")
            entry["goal"] = []
        losses: Dict[str, List[float]] = {}
        for lk in ("loss", "loss_actor", "loss_critic", "loss_hppo_catch_total",
                   "loss_hppo_catch_actor", "loss_hppo_catch_critic",
                   "loss_hppo_catch_discrete", "loss_hppo_catch_continuous", "decision_loss"):
            vals = series(d, lk)
            if vals:
                losses[lk.replace("loss_hppo_catch_", "catch_").replace("loss_", "")] = vals
        entry["losses"] = losses
        entry["accuracy"] = series(d, "decision_accuracy")
        entry["decision_reward"] = series(d, "decision_reward")
        data[key] = entry
    return data


def summary(run_dir: Path, data: Dict[str, Dict], window: int) -> str:
    lines = ["训练进度快照  ({})".format(run_dir), ""]
    header = "{:<10} {:>8} {:>12} {:>14} {:>10}".format("阶段", "回合", "回报(近半)", "成功/准确率", "更新次数")
    lines.append(header)
    lines.append("-" * len(header))
    for key, zh, en in STAGES:
        d = data.get(key) or {}
        r = d.get("return") or []
        g = d.get("goal") or []
        n = len(r)
        tail = max(1, n // 2)
        mu = sum(r[-tail:]) / tail if r else 0.0
        if d.get("kind") == "decision":
            acc = d.get("accuracy") or []
            rate = acc[-1] if acc else 0.0
            n = len(acc)
        else:
            rate = sum(g[-tail:]) / tail if g else 0.0
        updates = max((len(v) for v in (d.get("losses") or {}).values()), default=0)
        lines.append("{:<10} {:>8} {:>12.2f} {:>14.3f} {:>10}".format(zh, n, mu, rate, updates))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="训练日志绘图")
    ap.add_argument("--run-dir", default=str(ROOT / "results" / "main_hhppo" / "train" / "seed0"))
    ap.add_argument("--out", default=str(ROOT / "figures"))
    ap.add_argument("--window", type=int, default=20)
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_stage_data(run_dir, args.window)

    plot_reward(data, args.window, out_dir / "fig_reward.png")
    plot_success(data, args.window, out_dir / "fig_success.png")
    plot_loss(data, out_dir / "fig_loss.png")
    if data.get("decision"):
        plot_decision(data["decision"], out_dir / "fig_decision.png")

    print(summary(run_dir, data, args.window))
    print()
    print("已输出:")
    for name in ("fig_reward.png", "fig_success.png", "fig_loss.png", "fig_decision.png"):
        p = out_dir / name
        if p.exists():
            print("  {}".format(p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
