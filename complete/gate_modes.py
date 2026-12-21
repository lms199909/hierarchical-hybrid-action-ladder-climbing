# -*- coding: utf-8 -*-
"""动作空间三态对照的运行时开关。

三种模式（对同一批已训练模型做评估，与 no_gate 消融同一口径）：
* ``per_servo``（默认）：逐舵机门控，本文方法；
* ``global``：全局门控 —— 所有舵机共享第一个舵机的门控位；
* ``none``：无门控 —— 门控恒为 1（等价纯连续动作，已有 no_gate 消融覆盖）。

用法：``gate_modes.install("global")``，在评估入口调用一次即可。
"""
from __future__ import annotations

import os


def _broadcast_first(disc):
    """把第一个门控位广播到所有舵机。"""
    try:
        import numpy as np

        arr = np.array(disc).reshape(-1)
        arr[:] = arr[0]
        return arr
    except Exception:
        return disc


def install(mode: str | None = None) -> str:
    mode = (mode or os.environ.get("COMPLETE_GATE_MODE") or "per_servo").lower()
    if mode in ("", "per_servo", "per-servo", "default"):
        print("[gate_modes] 逐舵机门控（默认）")
        return "per_servo"

    if mode in ("none", "no_gate", "nogate"):
        os.environ["COMPLETE_NO_GATE"] = "1"
        print("[gate_modes] 无门控（门控恒为 1）")
        return "none"

    if mode == "global":
        from python_scripts.PPO.hppo.hppo_01 import HPPO as StageHPPO

        orig = StageHPPO.choose_action
        if getattr(orig, "_gate_mode_patched", False):
            print("[gate_modes] 全局门控（已安装）")
            return "global"

        def choose_action_global(self, obs, greedy=False):
            out = orig(self, obs, greedy=greedy)
            out["discrete_action"] = _broadcast_first(out["discrete_action"])
            return out

        choose_action_global._gate_mode_patched = True
        StageHPPO.choose_action = choose_action_global
        print("[gate_modes] 全局门控（所有舵机共享第一个门控位）")
        return "global"

    print("[gate_modes] 未知模式 %r，回退逐舵机门控" % mode)
    return "per_servo"
