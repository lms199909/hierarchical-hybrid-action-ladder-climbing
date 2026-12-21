"""本文方法：分层 4 阶段（决策 / 平地抓取 / 踩踏 / 梯级上抓取）。"""
from __future__ import annotations

from typing import Any, Dict

from ..config import get
from .base import Adapter


class MainHHPPOAdapter(Adapter):
    name = "main_hhppo"
    vendor_tag = "main_hhppo"
    project_config_module = "python_scripts.PPO.utils.Project_config"
    supported_stages = ["decision", "catch", "tai", "upper", "full_climb"]

    TRAIN_ENTRY = ("python_scripts.PPO.episode.PPO_episoid_0", "PPO_episoid_0")

    EVAL_ENTRIES = {
        "decision": ("python_scripts.PPO.test.decision_test", "run_batch_decision_models"),
        "catch": ("python_scripts.PPO.test.ground_catch_test", "run_batch_catch_models"),
        "tai": ("python_scripts.PPO.test.tai_test", "run_batch_tai_models"),
        "upper": ("python_scripts.PPO.test.upper_catch_test", "upper_grasp_test"),
        "full_climb": ("python_scripts.PPO.test.full_climb_test", "full_climb_test"),
    }

    def train(self, robot=None) -> None:
        train_cfg = get(self.cfg, "train", {}) or {}
        mode = str(train_cfg.get("mode") or "full")

        # 分阶段链式训练：只训一个目标阶段，前置阶段用冻结模型跑
        if mode == "chain":
            from .. import chain

            chain.run(self, robot)
            return

        stages = set(train_cfg.get("stages", []) or [])
        # [整合改动] 把 train.episodes 传给厂商的训练上限（厂商从环境变量读取）
        import os as _os
        _os.environ["COMPLETE_MAX_EPISODES"] = str(int(get(self.cfg, "train.episodes", 10000)))
        # [整合改动] P1-1 奖励权重敏感性：塑形项缩放因子（默认 1.0）
        _os.environ["COMPLETE_REWARD_MULT"] = str(float(get(self.cfg, "train.reward_mult", 1.0) or 1.0))
        # [整合改动] E8：去掉图像分支
        if get(self.cfg, "train.no_image", False) or get(self.cfg, "eval.no_image", False):
            _os.environ["COMPLETE_NO_IMAGE"] = "1"
        else:
            _os.environ.pop("COMPLETE_NO_IMAGE", None)

        kwargs: Dict[str, Any] = {
            "robot": robot,
            "train_decision": "decision" in stages,
            "train_catch": "catch" in stages,
            "train_tai": "tai" in stages,
            "train_upper": "upper" in stages,
            "reward_mode": str(get(self.cfg, "train.reward_mode", "rule")),
        }
        # 四个 model_path 传 None：让厂商代码从（已被改写到 run 目录的）checkpoint 目录里自动找最新模型
        for key in ("decision_model_path", "catch_model_path", "tai_model_path", "upper_model_path"):
            kwargs[key] = None

        module_path, func_name = self.TRAIN_ENTRY
        print(
            "[main_hhppo] 训练模式: full（四阶段耦合）；阶段: {}".format(
                ", ".join(s for s in ("decision", "catch", "tai", "upper") if s in stages) or "(空)"
            )
        )
        self.call_entry(module_path, func_name, kwargs)
