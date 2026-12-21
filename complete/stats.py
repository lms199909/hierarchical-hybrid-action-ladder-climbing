"""统计工具：置信区间、跨种子聚合、配对检验。

只依赖标准库，保证在没装 numpy/torch 的机器上也能出表。

为什么要 Wilson 而不是 ``k/n``
-----------------------------
100 回合里成功 63 次，报 ``63%`` 是不够的：同一个策略再跑 100 回合完全可能是 52%
或 73%。Wilson 区间在 n 小、比例靠近 0/1 时比正态近似稳，是二项比例的标准做法。
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

Z_95 = 1.96


def wilson_ci(successes: int, n: int, z: float = Z_95) -> Tuple[float, float]:
    """二项比例的 Wilson 置信区间。"""
    if n <= 0:
        return (0.0, 1.0)
    if successes < 0 or successes > n:
        raise ValueError(f"successes={successes} 不在 [0, {n}] 内")
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mean_std(values: Sequence[float]) -> Tuple[float, float]:
    """样本均值与样本标准差（n<2 时 std 记 0）。"""
    vals = [float(v) for v in values]
    if not vals:
        return (0.0, 0.0)
    mean = sum(vals) / len(vals)
    if len(vals) < 2:
        return (mean, 0.0)
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    return (mean, math.sqrt(var))


def bootstrap_ci(values: Sequence[float], samples: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> Tuple[float, float]:
    """对一组数（通常是各次运行的指标）做 percentile bootstrap 区间。"""
    import random as _random

    vals = [float(v) for v in values]
    if not vals:
        return (0.0, 0.0)
    if len(vals) == 1:
        return (vals[0], vals[0])

    rng = _random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(max(200, int(samples))):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int((alpha / 2) * len(means))]
    hi = means[min(len(means) - 1, int((1 - alpha / 2) * len(means)))]
    return (lo, hi)


def _comb(n: int, k: int) -> int:
    """3.7 兼容的二项系数（``math.comb`` 要 3.8+）。"""
    if k < 0 or k > n:
        return 0
    out = 1
    for i in range(min(k, n - k)):
        out = out * (n - i) // (i + 1)
    return out


def mcnemar_exact(b: int, c: int) -> float:
    """McNemar 精确检验（配对二分类）。

    ``b`` = A 成功而 B 失败的回合数，``c`` = 反之。返回双侧 p 值。
    只在"同一批回合上比较两个方法"时有效——这也正是统一评估协议的意义。
    """
    b, c = int(b), int(c)
    if b + c == 0:
        return 1.0
    n = b + c
    k = min(b, c)
    tail = sum(_comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def aggregate(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """按 (method, stage) 聚合多次运行。

    每条 ``records`` 需含 ``method``/``stage``/``seed``/``episodes``/``successes``。
    输出每个 (method, stage) 一行：跨种子的均值±标准差 + 合并样本的 Wilson 区间。
    """
    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in records:
        key = (str(rec["method"]), str(rec["stage"]))
        buckets.setdefault(key, []).append(rec)

    rows = []
    for (method, stage), recs in sorted(buckets.items()):
        rates = [r["successes"] / r["episodes"] for r in recs if r.get("episodes")]
        mean, std = mean_std(rates)
        total_n = sum(int(r["episodes"]) for r in recs)
        total_k = sum(int(r["successes"]) for r in recs)
        lo, hi = wilson_ci(total_k, total_n)
        rows.append(
            {
                "method": method,
                "stage": stage,
                "runs": len(recs),
                "seeds": sorted(int(r["seed"]) for r in recs),
                "episodes_total": total_n,
                "successes_total": total_k,
                "mean": mean,
                "std": std,
                "ci_low": lo,
                "ci_high": hi,
                "pooled": (total_k / total_n) if total_n else 0.0,
            }
        )
    return rows


def format_markdown_table(rows: List[Dict[str, Any]]) -> str:
    """把聚合结果渲染成 Markdown 表，直接可以贴进论文草稿。"""
    if not rows:
        return "（无数据）"
    header = "| 方法 | 阶段 | 运行数 | 种子 | 回合数 | 成功率(均值±std) | 95% Wilson CI |"
    sep = "|---|---|---|---|---|---|---|"
    lines = [header, sep]
    for r in rows:
        ci = f"[{r['ci_low'] * 100:.1f}, {r['ci_high'] * 100:.1f}]%"
        rate = f"{r['mean'] * 100:.1f}% ± {r['std'] * 100:.1f}%"
        seeds = ",".join(str(s) for s in r["seeds"])
        lines.append(
            f"| {r['method']} | {r['stage']} | {r['runs']} | {seeds} | {r['episodes_total']} | {rate} | {ci} |"
        )
    return "\n".join(lines)


def summarise_full_climb(cycles: Sequence[Dict[str, Any]], rung_height_m: float = 0.07) -> Dict[str, Any]:
    """整链测试汇总：成功率、最高/平均阶数、折算高度、失败阶段分布。"""
    if not cycles:
        return {"cycles": 0}

    total = len(cycles)
    successes = sum(1 for c in cycles if c.get("success"))
    rungs = [int(c.get("rungs", 0)) for c in cycles]
    max_rungs = max(rungs) if rungs else 0
    mean_rungs = sum(rungs) / total

    failures: Dict[str, int] = {}
    for c in cycles:
        if not c.get("success"):
            stage = c.get("failed_stage") or "unknown"
            failures[stage] = failures.get(stage, 0) + 1

    lo, hi = wilson_ci(successes, total)
    return {
        "cycles": total,
        "successes": successes,
        "success_rate": successes / total,
        "ci_low": lo,
        "ci_high": hi,
        "max_rungs": max_rungs,
        "mean_rungs": mean_rungs,
        "max_height_m": max_rungs * rung_height_m,
        "failure_distribution": dict(sorted(failures.items(), key=lambda kv: -kv[1])),
    }
