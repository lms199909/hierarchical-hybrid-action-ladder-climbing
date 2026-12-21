"""基线 1：单智能体 HPPO。

与主方法的结构差异（决定了它不能直接复用主方法的评估器）
* 入口 ``PPO_episoid_1`` **自己**创建 ``Environment()``，不接受外部 robot；
* 一个 Actor 同时输出 6 个离散动作（决策/抓取/抬腿）+ 5 个连续动作；
* 顶层依赖 ``torch_geometric``（GraphSAGE / GATConv / GCNConv），装不上就整个跑不起来；
* 仓库内只有 ``PPO_climb_test.run_climb_test`` 一个评估入口，逐阶段批测脚本没有随包提供。
"""
from __future__ import annotations

from typing import Any, Dict

from ..config import get
from .base import Adapter


class SingleHPPOAdapter(Adapter):
    name = "single_hppo"
    vendor_tag = "single_hppo"
    project_config_module = "python_scripts.Project_config"
    supported_stages = ["decision", "catch", "tai", "full_climb"]

    TRAIN_ENTRY = ("python_scripts.PPO.PPO_episoid_1", "PPO_episoid_1")

    # 仅有整链测试入口；逐阶段批测需另接主工程的评估器（见 README 待办）
    EVAL_ENTRIES = {
        "full_climb": ("complete.eval_greedy", "run_single"),
    }

    def train(self, robot=None) -> None:
        kwargs: Dict[str, Any] = {
            "model_path": None,
            "max_steps_per_episode": int(get(self.cfg, "max_steps_per_episode", 5)),
            "robot": robot,
        }
        module_path, func_name = self.TRAIN_ENTRY
        print("[single_hppo] 单个 HPPO 智能体训练（决策 + 抓取 + 抬腿一体）")
        self.call_entry(module_path, func_name, kwargs)
