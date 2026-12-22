# -*- coding: utf-8 -*-
"""Regenerate data-driven English figures affected by the completed P1 upper-rung results."""
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EN = ROOT / "figures_en"
TEST = ROOT / "results" / "main_hhppo" / "test"

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


def load_rows(path):
    return json.load(open(path, encoding="utf-8"))


def stage_points(path):
    rows = load_rows(path)
    pts = []
    for r in rows:
        nums = re.findall(r"\d+", Path(r["model_path"]).stem)
        pts.append((int(nums[-1]), float(r["success_rate"])))
    return sorted(pts)


def stage_mean(path):
    d = load_rows(path)
    vals = [float(x["success_rate"]) for x in d]
    return sum(vals) / len(vals)


def climb_rate(path):
    d = load_rows(path)
    r = [int(x["stairs_climbed"]) for x in d]
    return sum(1 for x in r if x >= 1) / len(r)


# ---------------------------------------------------------------- Figure 6
def fig_stage_curves():
    files = {
        "decision": TEST / "seed0" / "test_log" / "decision_main_20ckpt.json",
        "catch": TEST / "seed0" / "test_log" / "catch_main_20ckpt.json",
        "tai": TEST / "seed0" / "test_log" / "tai_ground_success_rates.json",
        "upper": TEST / "seed0" / "test_log" / "upper_ground_success_rates.json",
    }
    names = {"decision": "High-level decision", "catch": "Ground grasping",
             "tai": "Step treading", "upper": "Upper-rung grasping"}
    colors = {"decision": "#5B4B8A", "catch": "#2F5D8A", "tai": "#9E2B25", "upper": "#4C7A34"}
    data = {k: stage_points(v) for k, v in files.items()}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    for st, rows in data.items():
        ep = np.array([r[0] for r in rows])
        sr = np.array([r[1] for r in rows])
        half = 1.96 * np.sqrt(np.clip(sr * (1 - sr) / 100, 0, None))
        ax1.errorbar(ep, sr, yerr=np.maximum(half, 0.005), fmt="o-", ms=4, lw=1.3, capsize=2.5,
                     color=colors[st], label="%s (%d ckpts)" % (names[st], len(rows)))
    ax1.set_xlim(300, 10600)
    ax1.set_ylim(-0.03, 1.03)
    ax1.set_xlabel("Training episode")
    ax1.set_ylabel("Success rate (100 episodes)")
    ax1.set_title("(a) Stage success rate versus training episode")
    ax1.grid(alpha=0.3, ls="--")
    ax1.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=8.2, loc="lower right")

    labels, best, mean = [], [], []
    for st in ("decision", "catch", "tai", "upper"):
        vals = [x[1] for x in data[st]]
        labels.append(names[st]); best.append(max(vals)); mean.append(float(np.mean(vals)))
    x = np.arange(len(labels))
    ax2.bar(x - 0.19, mean, 0.38, label="mean over checkpoints", color="#9DB4D6")
    ax2.bar(x + 0.19, best, 0.38, label="best checkpoint", color="#1F3E6E")
    for i, (m, b) in enumerate(zip(mean, best)):
        ax2.text(i - 0.19, m, "%.3f" % (m + 1e-9), ha="center", va="bottom", fontsize=8)
        ax2.text(i + 0.19, b, "%.3f" % (b + 1e-9), ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylim(0, 1.14)
    ax2.set_ylabel("Success rate")
    ax2.set_title("(b) Mean and best checkpoint")
    ax2.grid(alpha=0.3, ls="--", axis="y")
    ax2.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(EN / "fig_e1_stages.png", dpi=300, bbox_inches="tight")
    fig.savefig(EN / "fig_e1_stages.pdf", bbox_inches="tight")
    plt.close(fig)
    print("fig_e1_stages: mean", ["%.3f" % v for v in mean], "best", ["%.3f" % v for v in best])


# ---------------------------------------------------------------- Figure 9
def fig_seeds():
    t0 = TEST / "seed0" / "test_log"
    t1 = TEST / "seed1" / "test_log"
    t2 = TEST / "seed2" / "test_log"
    values = [
        [stage_mean(t0 / "decision_main_20ckpt.json"), stage_mean(t0 / "catch_main_20ckpt.json"),
         stage_mean(t0 / "tai_ground_success_rates.json"), stage_mean(t0 / "upper_ground_success_rates.json"),
         climb_rate(TEST / "seed0" / "logs" / "full_climb_test_result.json")],
        [stage_mean(t1 / "decision_model_success_rates.json"), stage_mean(t1 / "catch_ground_success_rates.json"),
         stage_mean(t1 / "tai_ground_success_rates.json"), stage_mean(t1 / "upper_ground_success_rates.json"),
         climb_rate(TEST / "seed1" / "logs" / "full_climb_test_result.json")],
        [stage_mean(t2 / "decision_model_success_rates.json"), stage_mean(t2 / "catch_ground_success_rates.json"),
         stage_mean(t2 / "tai_ground_success_rates.json"), stage_mean(t2 / "upper_ground_success_rates.json"),
         climb_rate(TEST / "seed2" / "logs" / "full_climb_test_result.json")],
    ]
    labels = ["Decision", "Grasp", "Step", "Upper", "Full climb"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.4, 4.2))
    w = 0.26
    for i, (vals, color, name) in enumerate(zip(values, ("#1F3E6E", "#C0504D", "#9BBB59"), ("seed 0", "seed 1", "seed 2"))):
        ax.bar(x + (i - 1) * w, vals, w, label=name, color=color)
        for xi, v in zip(x, vals):
            ax.text(xi + (i - 1) * w, v + 0.012, "%.2f" % v, ha="center", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Success rate")
    ax.set_title("Stage and pipeline success rates across seeds")
    ax.grid(alpha=0.3, ls="--", axis="y")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(EN / "fig_seeds.png", dpi=300, bbox_inches="tight")
    fig.savefig(EN / "fig_seeds.pdf", bbox_inches="tight")
    plt.close(fig)
    print("fig_seeds:", [["%.3f" % v for v in row] for row in values])


# ---------------------------------------------------------------- Figure 10
def fig_threshold():
    x = [0.02, 0.03, 0.04, 0.05]
    catch = [0.000, 0.850, 0.970, 0.970]
    tai = [0.610, 0.990, 1.000, 0.990]
    upper = [0.930, 0.950, 0.950, 0.980]
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    ax.plot(x, catch, "o-", lw=2, ms=7, color="#1F3E6E", label="Ground grasping")
    ax.plot(x, tai, "s--", lw=2, ms=7, color="#C0504D", label="Step treading")
    ax.plot(x, upper, "d-.", lw=2, ms=7, color="#4C7A34", label="Upper-rung grasping")
    for xi, c, t in zip(x, catch, tai):
        ax.annotate("%.2f" % c, (xi, c), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8)
        ax.annotate("%.2f" % t, (xi, t), textcoords="offset points", xytext=(0, 21), ha="center", fontsize=8)
    ax.axvspan(0.038, 0.052, color="#9BBB59", alpha=0.18)
    ax.set_xlabel("Success threshold (m)")
    ax.set_ylabel("Stage success rate")
    ax.set_title("Effect of the success threshold")
    ax.set_xlim(0.01, 0.06)
    ax.set_ylim(0, 1.18)
    ax.grid(alpha=0.3, ls="--")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(EN / "fig_e13_threshold.png", dpi=300, bbox_inches="tight")
    fig.savefig(EN / "fig_e13_threshold.pdf", bbox_inches="tight")
    plt.close(fig)
    print("fig_e13_threshold updated with upper", upper)


if __name__ == "__main__":
    fig_stage_curves()
    fig_seeds()
    fig_threshold()
