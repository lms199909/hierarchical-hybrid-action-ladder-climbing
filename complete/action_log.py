# -*- coding: utf-8 -*-
"""P1-2：动作平滑度与门控刷新率记录器（不修改厂商代码）。

用法：在 ``base.evaluate`` 中调用 ``install()``（由 ``eval.action_log`` 开关控制）。
它在每个阶段策略的 ``choose_action`` 上挂一个记录钩子，训练/评估结束时把统计
写入 ``<run_dir>/logs/action_stats.json``。

指标：
* ``mean_abs_delta``：同一阶段相邻两步连续动作的平均绝对变化量（平滑度，越小越平稳）；
* ``gate_open_rate``：门控为 1 的比例（刷新率）；
* ``abs_delta_per_rung``：每登一阶所消耗的动作变化总量（能耗代理）。
"""
from __future__ import annotations

import atexit
import json
import os
from pathlib import Path

_RECORDS = []  # [(n_dims, discrete[], continuous[], step_index)]
_LAST = {}     # n_dims -> last continuous action
_INSTALLED = False


def _record(discrete, continuous):
    try:
        d = [float(x) for x in list(discrete)]
        c = [float(x) for x in list(continuous)]
    except Exception:
        return
    n = len(c)
    prev = _LAST.get(n)
    delta = 0.0
    if prev is not None and len(prev) == n:
        delta = sum(abs(a - b) for a, b in zip(c, prev))
    _LAST[n] = c
    _RECORDS.append((n, d, c, delta))


def _dump():
    if not _RECORDS:
        return
    run_dir = os.environ.get("COMPLETE_RUN_DIR")
    out = {}
    groups = {}
    for n, d, c, delta in _RECORDS:
        groups.setdefault(n, []).append((d, c, delta))
    for n, rows in sorted(groups.items()):
        steps = len(rows)
        deltas = [r[2] for r in rows[1:]] or [0.0]
        gates = [g for r in rows for g in r[0]] or [0.0]
        label = {3: "leg_3dof", 2: "arm_2dof", 1: "scalar"}.get(n, "dims%d" % n)
        out[label] = {
            "steps": steps,
            "mean_abs_delta": round(sum(deltas) / len(deltas), 5),
            "max_abs_delta": round(max(deltas), 5),
            "gate_open_rate": round(sum(gates) / len(gates), 4),
            "total_abs_delta": round(sum(deltas), 3),
        }
    if run_dir:
        p = Path(run_dir) / "logs" / "action_stats.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[action_log] 已写入", p)
        for k, v in out.items():
            print("[action_log] %-10s 步数 %4d | 平均 |Δa| %.4f | 门控开启率 %.3f"
                  % (k, v["steps"], v["mean_abs_delta"], v["gate_open_rate"]))


def install():
    global _INSTALLED
    if _INSTALLED:
        return True
    try:
        from python_scripts.PPO.hppo.hppo_01 import HPPO as StageHPPO
    except Exception as exc:  # noqa: BLE001
        print("[action_log] 安装失败:", exc)
        return False

    orig = StageHPPO.choose_action
    if getattr(orig, "_action_log_patched", False):
        _INSTALLED = True
        return True

    def choose_action_logged(self, obs, greedy=False):
        out = orig(self, obs, greedy=greedy)
        try:
            _record(out.get("discrete_action", []), out.get("continuous_action", []))
        except Exception:
            pass
        return out

    choose_action_logged._action_log_patched = True
    StageHPPO.choose_action = choose_action_logged
    atexit.register(_dump)
    _INSTALLED = True
    print("[action_log] 已启用：记录动作平滑度与门控刷新率")
    return True
