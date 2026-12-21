"""基线 2：多智能体 PPO（``Multi-Stage_Hybrid_Training``）。

结构
* 抓取：一个 ``PPO(act_dim=2)``（注意：分肩/臂的写法在源码里被注释掉了）；
* 踩踏：三个独立 ``PPO2()``，分别控制 LegUpper / LegLower / Ankle。

已知问题（整合时必须保留这条注释，否则会重蹈覆辙）
* 历史日志里踩踏阶段 4557 步只有 11 次成功（0.24%），且 ``loss`` 只有 569 次非零，
  说明 ``learn()`` 大量回合被样本不足提前 return —— **该基线踩踏阶段并未真正训练**。
* 全工程没有测试/批测入口，评估需要另接主工程评估器。
"""
from __future__ import annotations

from typing import Any, Dict

from ..config import get
from .base import Adapter


class MultiPPOAdapter(Adapter):
    name = "multi_ppo"
    vendor_tag = "multi_ppo"
    project_config_module = "python_scripts.Project_config"
    supported_stages = ["catch", "tai", "full_climb"]   # [整合改动] 允许走统一贪心评估入口

    # 该入口内部会依次跑抓取与踩踏（见 PPO_episoid_1.py 的 import）
    TRAIN_ENTRY = ("python_scripts.PPO.PPO_episoid_1", "PPO_episoid_1")

    # 未随包提供评估脚本
    EVAL_ENTRIES: Dict[str, Any] = {
        "full_climb": ("complete.eval_greedy", "run_multi"),
    }

    def train(self, robot=None) -> None:
        kwargs: Dict[str, Any] = {
            "model_path": None,
            "max_steps_per_episode": int(get(self.cfg, "max_steps_per_episode", 500)),
            "robot": robot,
        }
        module_path, func_name = self.TRAIN_ENTRY
        print("[multi_ppo] 多智能体训练（抓取 1 个 PPO + 踩踏 3 个 PPO2）")
        print("[multi_ppo] 注意：历史踩踏成功率仅 0.24%，复现前先确认 learn() 触发条件已修复")
        self.call_entry(module_path, func_name, kwargs)
