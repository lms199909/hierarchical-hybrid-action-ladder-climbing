"""实验注册表：换实验只改这里（或加一个 configs/*.json）。

每个条目描述
* ``method``    —— 结果里记的方法名（统计时按它分组）；
* ``vendor``    —— ``vendor/`` 下对应目录名；
* ``stages``    —— 该方法**实际支持**的阶段（少写的阶段在 plan 里会标出来）；
* ``adapter``   —— 适配器类的导入路径（延迟导入，避免一进 CLI 就拉起 torch）。
"""
from __future__ import annotations

import importlib
from typing import Any, Dict, List

EXPERIMENTS: Dict[str, Dict[str, Any]] = {
    "main_hhppo": {
        "method": "main_hhppo",
        "vendor": "main_hhppo",
        "label": "本文方法（分层 4 阶段）",
        "stages": ["decision", "catch", "tai", "upper", "full_climb"],
        "adapter": "complete.adapters.main_hhppo:MainHHPPOAdapter",
        "notes": "阶段独立训练 + 调度器串联；供应商代码无 torch_geometric 依赖。",
    },
    "chain_upper": {
        "method": "main_hhppo",
        "vendor": "main_hhppo",
        "label": "本文方法（分阶段：上层抓取）",
        "stages": ["upper"],
        "adapter": "complete.adapters.main_hhppo:MainHHPPOAdapter",
        "notes": "只训上层抓取，抓取/踩踏用冻结模型跑；每回合约 16–20 s（耦合模式 67 s）。",
    },
    "chain_tai": {
        "method": "main_hhppo",
        "vendor": "main_hhppo",
        "label": "本文方法（分阶段：踩踏）",
        "stages": ["tai"],
        "adapter": "complete.adapters.main_hhppo:MainHHPPOAdapter",
        "notes": "只训踩踏，抓取用冻结模型跑。",
    },
    "single_hppo": {
        "method": "single_hppo",
        "vendor": "single_hppo",
        "label": "基线 1（单智能体 HPPO）",
        "stages": ["decision", "catch", "tai", "full_climb"],
        "adapter": "complete.adapters.single_hppo:SingleHPPOAdapter",
        "notes": "一个 Actor 同时输出 6 离散 + 5 连续动作；依赖 torch_geometric。",
    },
    "multi_ppo": {
        "method": "multi_ppo",
        "vendor": "multi_ppo",
        "label": "基线 2（多智能体 PPO）",
        "stages": ["catch", "tai"],
        "adapter": "complete.adapters.multi_ppo:MultiPPOAdapter",
        "notes": "踩踏阶段为 LegUpper/LegLower/Ankle 三个独立 PPO2；历史踩踏成功率 0.24%。",
    },
}


class UnknownExperiment(KeyError):
    pass


def get(name: str) -> Dict[str, Any]:
    if name not in EXPERIMENTS:
        raise UnknownExperiment(f"未注册的实验 {name!r}，可选: {', '.join(EXPERIMENTS)}")
    return EXPERIMENTS[name]


def names() -> List[str]:
    return sorted(EXPERIMENTS)


def load_adapter(name: str, cfg: Dict[str, Any]):
    """实例化适配器（此时不导入厂商代码）。"""
    entry = get(name)
    module_path, _, cls_name = entry["adapter"].partition(":")
    module = importlib.import_module(module_path)
    cls = getattr(module, cls_name)
    adapter = cls(cfg)

    # 配置里的 method 必须与适配器自报的名字一致，否则结果会被打上错误的方法标签
    declared = cfg.get("method")
    actual = getattr(adapter, "name", None)
    if declared and actual and declared != actual:
        raise ValueError(
            "配置的 method={!r} 与适配器 {} 的 name={!r} 不一致；"
            "改实验请同时改 configs 里的 experiment 与 method。".format(declared, cls_name, actual)
        )
    return adapter


def describe_table() -> str:
    rows = ["| 实验名 | 说明 | 支持阶段 | 备注 |", "|---|---|---|---|"]
    for name in names():
        e = EXPERIMENTS[name]
        rows.append(
            "| {} | {} | {} | {} |".format(
                name, e["label"], ", ".join(e["stages"]), e.get("notes", "")
            )
        )
    return "\n".join(rows)
