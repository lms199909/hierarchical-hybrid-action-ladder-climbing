# -*- coding: utf-8 -*-
"""统一协议评估：让两个基线在“贪心 + 不更新”的条件下跑自己的回合流程。

设计要点
--------
基线工程的训练循环本身已经实现了完整的动作映射，缺的只是两件事：
1. 动作是**采样**出来的（含探索），不是贪心；
2. 每回合都会调用 ``learn()`` 更新参数。

本模块不修改厂商代码，而是在运行时做两处替换：

* **贪心采样**：把 ``torch.distributions`` 的 ``sample()`` 临时替换为
  ``Bernoulli`` 取 ``probs >= 0.5``、``Normal`` 取均值、``Categorical`` 取 argmax；
* **禁止更新**：把各 agent 类的 ``learn`` 替换为空实现。

因此评估所用的状态/动作映射与训练完全一致，唯一差别是“不探索、不学习”，
这就是本文主方法使用的贪心评估口径。
"""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.distributions as D

_SENTINEL = object()


# ---------------------------------------------------------------- 贪心采样
@contextlib.contextmanager
def greedy_sampling():
    """在上下文内把分布采样替换为贪心取值。"""
    orig_bernoulli = D.Bernoulli.sample
    orig_normal = D.Normal.sample
    orig_categorical = D.Categorical.sample

    def bernoulli_greedy(self, sample_shape=torch.Size()):
        with torch.no_grad():
            return (self.probs >= 0.5).to(self.probs.dtype)

    def normal_greedy(self, sample_shape=torch.Size()):
        with torch.no_grad():
            return self.mean

    def categorical_greedy(self, sample_shape=torch.Size()):
        with torch.no_grad():
            return self.probs.argmax(dim=-1)

    D.Bernoulli.sample = bernoulli_greedy
    D.Normal.sample = normal_greedy
    D.Categorical.sample = categorical_greedy
    try:
        print("[eval_greedy] 已切换到贪心采样")
        yield
    finally:
        D.Bernoulli.sample = orig_bernoulli
        D.Normal.sample = orig_normal
        D.Categorical.sample = orig_categorical
        print("[eval_greedy] 已恢复采样")


# ---------------------------------------------------------------- 禁止更新
def disable_learning(module_names):
    """把若干模块里的 agent 类的 learn 方法替换为空实现。"""
    import importlib

    patched = []
    for mod_name in module_names:
        try:
            mod = importlib.import_module(mod_name)
        except Exception as exc:  # noqa: BLE001
            print("[eval_greedy] 跳过模块 %s: %s" % (mod_name, exc))
            continue
        for attr in dir(mod):
            obj = getattr(mod, attr)
            if isinstance(obj, type) and hasattr(obj, "learn") and obj.learn is not None:
                if getattr(obj, "_eval_noop_learn", False):
                    continue
                def _noop(self, *a, **kw):
                    return 0.0
                obj.learn = _noop
                obj._eval_noop_learn = True
                patched.append("%s.%s" % (mod_name, attr))
    if patched:
        print("[eval_greedy] 已禁用更新:", ", ".join(patched))
    return patched


# ---------------------------------------------------------------- 结果汇总
def _summarize(log_dir: Path, cycles: int) -> Dict[str, Any]:
    """从厂商日志里读出每回合 goal/catch 情况，整理成统一结构。"""
    out = {"cycles": cycles, "files": [], "goal_1": 0, "records": 0}
    if not log_dir.exists():
        return out
    for f in sorted(log_dir.glob("*.json")):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        # 两种日志格式：多智能体用 goal 列表；单智能体用 records 列表
        goal = d.get("goal") or []
        if goal:
            out["files"].append(f.name)
            out["records"] += len(goal)
            out["goal_1"] += sum(1 for g in goal if g == 1)
            continue
        recs = d.get("records") or []
        if recs:
            out["files"].append(f.name)
            out["records"] += len(recs)
            out["goal_1"] += sum(1 for r in recs if (r.get("catch_reward") or 0) > 20)
            out.setdefault("action_types", {})
            for r in recs:
                k = str(r.get("action_type"))
                out["action_types"][k] = out["action_types"].get(k, 0) + 1
        rates = [float(x) for x in (d.get("success_rate") or []) if isinstance(x, (int, float))]
        if rates:
            out.setdefault("vendor_success_rate", rates[-1])
    out["goal_rate"] = (out["goal_1"] / out["records"]) if out["records"] else 0.0
    return out


def _write(result_path: Path, payload: Dict[str, Any]) -> None:
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[eval_greedy] 结果写入:", result_path)


def start_watchdog(robot, stall_seconds: float = 60.0, poll: float = 5.0):
    """仿真时间停滞检测：停滞时把所有线程的调用栈写入文件。

    为什么写文件：控制台的 faulthandler 输出用户不方便回传，写文件后可直接读取。
    """
    import sys
    import threading
    import time
    import traceback

    run_root = _run_root
    out_path = Path(os.environ.get("COMPLETE_RUN_DIR", ".")) / "logs" / "stall_stack.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _dump(reason):
        lines = ["=" * 70, "时间: %s" % time.strftime("%Y-%m-%d %H:%M:%S"), "原因: %s" % reason]
        try:
            lines.append("robot.getTime() = %.3f" % float(robot.getTime()))
        except Exception:
            lines.append("robot.getTime() 不可读")
        frames = sys._current_frames()
        for tid, frame in frames.items():
            lines.append("\n--- thread %s ---" % tid)
            lines.extend("".join(traceback.format_stack(frame)).splitlines())
        text = "\n".join(lines) + "\n"
        try:
            with open(out_path, "a", encoding="utf-8") as fh:
                fh.write(text)
            print("[eval_greedy] 已把停滞堆栈写入: %s" % out_path)
        except Exception as exc:  # noqa: BLE001
            print("[eval_greedy] 写堆栈失败: %s" % exc)

    def _loop():
        try:
            last = float(robot.getTime())
        except Exception:
            return
        stall = 0.0
        while True:
            time.sleep(poll)
            try:
                now = float(robot.getTime())
            except Exception:
                return
            if abs(now - last) < 1e-9:
                stall += poll
                if stall >= stall_seconds:
                    _dump("仿真时间停滞 %.0f 秒" % stall)
                    stall = 0.0
            else:
                stall = 0.0
                last = now

    th = threading.Thread(target=_loop, name="eval-watchdog", daemon=True)
    th.start()
    print("[eval_greedy] 看门狗已启动（停滞 %.0f 秒写堆栈到 %s）" % (stall_seconds, out_path))
    return th


def _run_root() -> Path:
    return Path(os.environ.get("COMPLETE_RUN_DIR", ".")).resolve()


# ---------------------------------------------------------------- 单智能体
def run_single(robot=None, episodes: int = 100, **_ignored) -> Dict[str, Any]:
    from python_scripts.PPO.PPO_episoid_1 import PPO_episoid_1
    import python_scripts.PPO.hppo as hppo_mod
    import python_scripts.PPO.PPO_PPOnet as net_mod

    patches = disable_learning([hppo_mod.__name__, net_mod.__name__])
    os.environ["COMPLETE_MAX_EPISODES"] = str(int(episodes))
    if robot is not None:
        start_watchdog(robot)
    with greedy_sampling():
        PPO_episoid_1(robot=robot)
    run = _run_root()
    log_dir = run / "logs" / "single_log_path_PPO"
    res = _summarize(log_dir, int(episodes))
    res["method"] = "single_hppo"
    res["patched"] = patches
    _write(run / "logs" / "greedy_stage_result.json", res)
    return res


# ---------------------------------------------------------------- 多智能体
def run_multi(robot=None, episodes: int = 100, **_ignored) -> Dict[str, Any]:
    """多智能体的“检查点测试”就是它自带的 100 轮评估。

    厂商循环在 ``i % 400 == 0`` 时会自动跑 NUM_TEST_EPISODES 轮测试，
    因此这里只让它跑 **1 个回合**（加载的那一个 cycle），测试跑完即退出，
    避免继续训练几千个回合。
    """
    from python_scripts.PPO.PPO_episoid_1 import PPO_episoid_1
    import python_scripts.PPO.PPO_PPOnet as ppo_mod
    import python_scripts.PPO.PPO_PPOnet_2 as ppo2_mod

    patches = disable_learning([ppo_mod.__name__, ppo2_mod.__name__])
    os.environ["COMPLETE_MAX_EPISODES"] = "1"          # 1 个回合 → 触发检查点测试 → 退出
    os.environ["COMPLETE_TEST_EPISODES"] = str(int(episodes))   # 测试轮数由配置决定
    if robot is not None:
        start_watchdog(robot)
    with greedy_sampling():
        PPO_episoid_1(robot=robot)
    run = _run_root()
    res = {"method": "multi_ppo", "episodes": int(episodes), "patched": patches}
    for key, sub in (("catch", "catch_log_path_PPO"), ("tai", "tai_log_path_PPO")):
        res[key] = _summarize(run / "logs" / sub, int(episodes))
    _write(run / "logs" / "greedy_stage_result.json", res)
    return res
