"""配置加载、校验与实验切换。

设计要点
--------
* 所有实验共享 ``configs/base.json``，单个实验配置只写差异项，加载时深合并。
* ``experiment`` 决定用哪套方法（见 :mod:`complete.registry`），``method`` 必须与之一致。
* 配置的哈希用于把"某次结果属于哪份配置"钉死，写进每条结果记录，避免结果来源不可追溯。
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"
STAGE_ORDER = ("decision", "catch", "tai", "upper", "full_climb")

REQUIRED_KEYS = ("experiment", "method", "mode", "seeds")

# 参与哈希计算的键；以 ``_`` 开头的运行时键被排除。
_HASH_EXCLUDE = {"_source", "_hash"}


class ConfigError(ValueError):
    """配置不合法。"""


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """递归合并两个字典，``override`` 优先。"""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """加载并校验一份实验配置。"""
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    if not cfg_path.exists():
        raise ConfigError(f"配置文件不存在: {cfg_path}")

    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    base_path = CONFIG_DIR / "base.json"
    base = json.loads(base_path.read_text(encoding="utf-8"))

    cfg = deep_merge(base, raw)
    if overrides:
        cfg = deep_merge(cfg, overrides)

    validate(cfg)
    cfg["_source"] = _relative_to_root(cfg_path)
    cfg["_hash"] = config_hash(cfg)
    return cfg


def _relative_to_root(path: Path) -> str:
    """3.7 兼容的相对路径（``Path.is_relative_to`` 要 3.9+）。"""
    try:
        rel = os.path.relpath(str(path), str(PROJECT_ROOT))
    except ValueError:
        return str(path)
    if rel.startswith(".."):
        return str(path)
    return rel.replace(os.sep, "/")


def validate(cfg: Dict[str, Any]) -> None:
    """最小校验：缺项就直接报错，别让错误跑到 Webots 里才炸。"""
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ConfigError(f"缺少必需字段: {', '.join(missing)}")

    if cfg["mode"] not in ("train", "test"):
        raise ConfigError(f"mode 只能是 train / test，当前为 {cfg['mode']!r}")

    seeds = cfg["seeds"]
    if not isinstance(seeds, list) or not seeds:
        raise ConfigError("seeds 必须是非空列表")
    if len(set(seeds)) != len(seeds):
        raise ConfigError("seeds 中存在重复值")
    for s in seeds:
        if not isinstance(s, int) or s < 0:
            raise ConfigError(f"种子必须是非负整数，当前为 {s!r}")

    stages = cfg.get("stages")
    if not stages:
        raise ConfigError("stages 不能为空")
    unknown = [s for s in stages if s not in STAGE_ORDER]
    if unknown:
        raise ConfigError(f"未知阶段: {unknown}，可选 {list(STAGE_ORDER)}")

    episodes = cfg.get("episodes_per_stage")
    if not isinstance(episodes, int) or episodes <= 0:
        raise ConfigError("episodes_per_stage 必须是正整数")

    # 阈值必须落在 (0, 1) 内——单位是米，这套机器人不可能是毫米级精度。
    for stage, tol in (cfg.get("eval", {}).get("success_distance") or {}).items():
        if tol is None:
            continue
        if not (0 < float(tol) < 1):
            raise ConfigError(f"eval.success_distance[{stage}] 不合理: {tol}")


def config_hash(cfg: Dict[str, Any]) -> str:
    """对配置做稳定哈希（排除运行时键）。"""
    payload = {k: v for k, v in cfg.items() if k not in _HASH_EXCLUDE}
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def get(cfg: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    """按 ``a.b.c`` 取值。"""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def stage_list(cfg: Dict[str, Any]) -> Iterable[str]:
    """按固定顺序返回本实验要跑的阶段（配置里写了哪些就跑哪些）。"""
    wanted = set(cfg.get("stages") or [])
    return [s for s in STAGE_ORDER if s in wanted]


def describe(cfg: Dict[str, Any]) -> str:
    """人读的配置摘要，``plan`` 命令会打印它。"""
    stages = ", ".join(stage_list(cfg)) or "(空)"
    seeds = ", ".join(str(s) for s in cfg["seeds"])
    tol = get(cfg, "eval.success_distance", {})
    tol_txt = ", ".join(f"{k}={v}" for k, v in tol.items() if v is not None) or "无"
    return "\n".join(
        [
            f"实验        : {cfg['experiment']}  (method={cfg['method']})",
            f"模式        : {cfg['mode']}",
            f"阶段        : {stages}",
            f"种子        : {seeds}",
            f"每阶段回合  : {cfg.get('episodes_per_stage')}",
            f"成功阈值(m) : {tol_txt}",
            f"确定性      : {cfg.get('deterministic')}",
            f"配置来源    : {cfg.get('_source')}",
            f"配置哈希    : {cfg.get('_hash')}",
        ]
    )
