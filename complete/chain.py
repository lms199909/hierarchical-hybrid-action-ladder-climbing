"""分阶段链式训练：只训一个目标阶段，前置阶段用已冻结的模型跑一遍。

解决的问题
----------
原来的总调度器把四个计数器耦合在一起：决策每轮 +1，其余只在被选中时 +1。
实测触发比例是 抓取 48% / 踩踏 25% / 上层 4.2%，于是等四个都到 10000
需要约 23.8 万次决策（约 8 天），而其中 96% 的算力花在"等上层被抓到"。

这里的做法是**保留真实的前置状态分布**，只去掉调度器的等待：

    tai   训练：每回合 = 冻结的抓取跑一遍 → 训练踩踏
    upper 训练：每回合 = 冻结的抓取 + 冻结的踩踏跑一遍 → 训练上层抓取

也就是说每个目标回合都是"紧跟着前置成功"开始的，和整链里的分布一致
（不像"直接把机器人摆到台阶上"那样引入分布偏移），但省掉了决策循环、
无关阶段和调度开销。

另外，**保存由本模块自己完成**（``complete.checkpoint_io``），不依赖厂商的
``safe_save_checkpoint``，避免"跑完没有模型"。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import checkpoint_io
from .config import PROJECT_ROOT
from .logs import log

# 每个阶段对应的厂商入口与 agent 名字
STAGE_SPEC = {
    "catch": {
        "module": "python_scripts.PPO.episode.PPO_episoid_1",
        "func": "PPO_catch_episoid",
        "agent": "catch_agent",
        "ckpt_key": "model_path_catch_PPO_h",
        "file_pattern": "catch_hppo_{episode}.ckpt",
    },
    "tai": {
        "module": "python_scripts.PPO.episode.PPO_episoid_2",
        "func": "PPO_tai_episoid",
        "agent": "tai_agent",
        "ckpt_key": "model_path_tai_PPO_h",
        "file_pattern": "tai_agent_{total}_{episode}.ckpt",
    },
    "upper": {
        "module": "python_scripts.PPO.episode.PPO_episoid_3",
        "func": "PPO_upper_episoid",
        "agent": "upper_agent",
        "ckpt_key": "model_path_upper_PPO_h",
        "file_pattern": "upper_agent_{total}_{episode}.ckpt",
    },
}

# 目标阶段 → 需要先跑通的前置阶段（顺序即执行顺序）
PREFIX = {
    "catch": [],
    "tai": ["catch"],
    "upper": ["catch", "tai"],
}


class ChainError(RuntimeError):
    pass


def _ckpt_dir(path_list: Dict[str, Any], stage: str, fallback: Path) -> Path:
    key = STAGE_SPEC[stage]["ckpt_key"]
    value = path_list.get(key)
    return Path(value) if value else fallback / key


def _load_agents(root: Path, adapter, path_list: Dict[str, Any], stage: str, seed: int):
    """建出四个 agent，并把前置阶段的权重加载进来。"""
    utils = __import__("python_scripts.PPO.utils.utils", fromlist=["make_agents"])
    decision_agent, catch_agent, tai_agent, upper_agent = utils.make_agents()

    agents = {"catch": catch_agent, "tai": tai_agent, "upper": upper_agent}
    manifest = checkpoint_io.load_manifest(root, adapter.cfg["experiment"])

    for s in ("catch", "tai"):
        # 目标阶段自己不预加载；前置阶段按清单里的"最优"加载
        best = checkpoint_io.best_model(manifest, s, seed=seed)
        path = best["path"] if best else None
        if path is None:
            cand_dir = _ckpt_dir(path_list, s, root)
            latest = sorted(cand_dir.glob("*.ckpt")) if cand_dir.exists() else []
            path = str(latest[-1]) if latest else None
        if path and Path(path).exists():
            try:
                import torch

                ckpt = torch.load(str(path), map_location="cpu")
                state = ckpt.get("policy", ckpt) if isinstance(ckpt, dict) else ckpt
                agents[s].policy.load_state_dict(state)
                log("[chain] 已加载前置模型 {} ← {}".format(s, Path(path).name))
            except Exception as exc:  # noqa: BLE001
                log("[chain] 加载 {} 失败（{}），将使用随机初始化".format(s, exc))
        else:
            log("[chain] 警告：没有找到 {} 的模型，前置阶段将由随机策略执行".format(s))
    return decision_agent, catch_agent, tai_agent, upper_agent


def run(adapter, robot=None) -> None:
    """执行分阶段链式训练。配置来自 ``cfg['train']``：

    ``train.target``      目标阶段（catch / tai / upper），默认 upper
    ``train.episodes``    目标阶段要训练的回合数
    ``train.save_every``  每多少回合存一次（本模块自己存）
    ``train.settle_ms``   可选的整定等待覆盖，如 {"raise_head": 300, "open_gripper": 400, "before_upper": 1200, "straighten": 600}
    """
    cfg = adapter.cfg
    root = PROJECT_ROOT
    experiment = str(cfg["experiment"])
    seed = int(cfg.get("seed", 0))

    adapter.setup_python_path()   # 保证 python_scripts.* 可导入

    target = str(cfg.get("train", {}).get("target") or "upper")
    if target not in STAGE_SPEC:
        raise ChainError("未知目标阶段 {!r}，可选 {}".format(target, list(STAGE_SPEC)))
    episodes = int(cfg.get("train", {}).get("episodes") or 10000)
    save_every = int(cfg.get("train", {}).get("save_every") or 500)
    settle = cfg.get("train", {}).get("settle_ms") or {}

    pc = adapter.project_config()
    path_list = getattr(pc, "path_list", {})
    run_path = Path(adapter.run_path)

    from python_scripts.PPO.utils.Webots_interfaces import Environment

    decision_agent, catch_agent, tai_agent, upper_agent = _load_agents(root, adapter, path_list, target, seed)
    agents = {"catch": catch_agent, "tai": tai_agent, "upper": upper_agent}
    env = Environment(robot)

    prefix = PREFIX[target]
    log("[chain] 目标阶段={} 前置={} 回合数={} 每{}存一次".format(
        target, "→".join(prefix) or "无", episodes, save_every))

    counters = {"catch": 0, "tai": 0, "upper": 0}
    ok_hist: List[int] = []
    saved = 0

    for episode in range(1, episodes + 1):
        env.reset()
        env.wait(int(settle.get("reset_wait", 500)))

        # ---- 前置阶段：用冻结模型跑，不更新 ----
        prefix_ok = True
        for stage in prefix:
            success = _run_stage(
                adapter, stage, env, agents[stage], episode=counters[stage] + 1,
                total_episode=episode, train=False, cfg=cfg,
            )
            counters[stage] += 1
            if not success:
                prefix_ok = False
                break

        if not prefix_ok:
            ok_hist.append(0)
            log("[chain] ep{:>5} 前置未通过，跳过目标阶段".format(episode))
            continue

        # 上层抓取前的固定准备（等待时长可由配置压缩）
        if target == "upper" and "tai" in prefix:
            _prepare_upper(env, settle, log)

        # ---- 目标阶段：训练 ----
        success = _run_stage(
            adapter, target, env, agents[target], episode=counters[target] + 1,
            total_episode=episode, train=True, cfg=cfg,
        )
        counters[target] += 1
        ok_hist.append(1 if success else 0)

        if episode % 20 == 0:
            recent = ok_hist[-100:]
            log("[chain] ep{:>5}/{} 目标成功率(近{})= {:.3f}".format(
                episode, episodes, len(recent), sum(recent) / max(1, len(recent))))

        if episode % save_every == 0:
            saved += _save(adapter, target, agents[target], episode, seed, root)

    log("[chain] 结束：目标阶段 {} 共 {} 回合，保存 {} 次".format(target, counters[target], saved))


def _run_stage(adapter, stage: str, env, agent, episode: int, total_episode: int, train: bool, cfg) -> bool:
    """调用厂商的单阶段回合函数。返回该回合是否成功。"""
    spec = STAGE_SPEC[stage]
    module = adapter._entry_module(spec["module"])
    fn = getattr(module, spec["func"], None)
    if fn is None:
        raise ChainError("找不到入口 {}.{}".format(spec["module"], spec["func"]))

    run_path = Path(adapter.run_path)
    kwargs = {
        "existing_env": env,
        "episode": episode,
        "total_episode": total_episode,
        "min_episodes_to_finish": int(cfg.get("train", {}).get("episodes") or 10000),
        # 前置阶段一律冻结
        "train_catch": bool(train and stage == "catch"),
        "train_tai": bool(train and stage == "tai"),
        "save_catch_checkpoint": False,   # 保存统一由本模块负责
        "save_tai_checkpoint": False,
        "save_upper_checkpoint": False,
    }
    if stage == "catch":
        kwargs["catch_agent"] = agent
    elif stage == "tai":
        kwargs["tai_agent"] = agent
        kwargs["keep_pose_on_success"] = True
    else:
        kwargs["upper_agent"] = agent

    out = adapter.call(fn, kwargs)
    if isinstance(out, tuple):
        # PPO_catch_episoid 返回 (success, episode)；tai/upper 返回 success
        return bool(out[0])
    return bool(out)


def _prepare_upper(env, settle: Dict[str, Any], log_fn) -> None:
    """复现 PPO_episoid_0 里 upper 之前的准备动作，等待时长可压缩。"""
    try:
        env.raise_head_for_upper_grasp(settle_ms=int(settle.get("raise_head", 600)))
        env.open_grippers_fully(settle_ms=int(settle.get("open_gripper", 800)))
        env.withdraw_left_from_step()
        env.wait(int(settle.get("before_upper", 3000)))
    except Exception as exc:  # noqa: BLE001
        log_fn("[chain] 上层准备动作失败（{}），继续".format(exc))


def _save(adapter, stage: str, agent, episode: int, seed: int, root: Path) -> int:
    """自己保存（不经过厂商），并登记到模型清单。"""
    path_list = getattr(adapter.project_config(), "path_list", {})
    ckpt_dir = _ckpt_dir(path_list, stage, Path(adapter.run_path) / "ckpt")
    path = ckpt_dir / "{}_{}.ckpt".format(stage, episode)
    try:
        saved = checkpoint_io.save_agent(agent, path)
        checkpoint_io.append_entry(root, adapter.cfg["experiment"], stage, saved, episode, seed)
        log("[chain] 已保存 {}（{:.1f} MB）".format(saved.name, saved.stat().st_size / 1048576))
        return 1
    except checkpoint_io.CheckpointSaveError as exc:
        log("[chain] 保存失败：{}".format(exc))
        return 0
