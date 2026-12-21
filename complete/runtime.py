"""运行上下文解析：选哪个实验、哪个种子、结果写哪里。

优先级（从高到低）：

1. 函数参数 ``config_path``（内部用，外部很少用）；
2. 环境变量 ``COMPLETE_CONFIG`` / ``COMPLETE_SEED``（``launch.ps1`` 会用）；
3. **``complete/selection.py`` 里的 ``SELECTED_EXPERIMENT`` / ``SELECTED_SEED``** —— 默认走这条；
4. 都没有 → 报错，并提示去改 ``complete/selection.py``。

没有控制台输入、没有文件轮询、不会阻塞。
"""
from __future__ import annotations

import importlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from . import results as results_mod
from .config import PROJECT_ROOT, load_config

SELECTION_FILE = PROJECT_ROOT / "complete" / "selection.py"


class RuntimeConfigError(RuntimeError):
    """找不到可用的实验配置。"""


@dataclass
class RunContext:
    cfg: Dict[str, Any]
    cfg_path: Path
    seed: int
    run_dir: Path
    source: str  # 这份配置是怎么被选中的，便于排错


def project_root(anchor: str | Path, up: int = 0) -> Path:
    """定位工程根：优先环境变量，否则从 anchor 往上 ``up`` 层。"""
    env = os.environ.get("COMPLETE_ROOT")
    if env and os.path.isdir(env):
        return Path(env).resolve()
    path = Path(anchor).resolve()
    for _ in range(up):
        path = path.parent
    return path


# ------------------------------------------------------------------ selection
def read_selection(root: Optional[Path] = None) -> Dict[str, Any]:
    """读 ``complete/selection.py`` 里的三个常量。"""
    module_name = "complete.selection"
    try:
        module = importlib.import_module(module_name)
        importlib.reload(module)
    except Exception:
        module = None

    def _get(name, default=None):
        return getattr(module, name, default) if module is not None else default

    return {
        "experiment": _get("SELECTED_EXPERIMENT", None),
        "seed": _get("SELECTED_SEED", 0),
        "overrides": _get("OVERRIDES", {}) or {},
    }


def write_selection(
    experiment: str,
    seed: int,
    root: Optional[Path] = None,
    mode: Optional[str] = None,
) -> Path:
    """把选择写回 ``complete/selection.py``（只改常量，保留注释）。"""
    path = Path(root) / "complete" / "selection.py" if root else SELECTION_FILE
    text = path.read_text(encoding="utf-8")

    text, n1 = re.subn(
        r'^SELECTED_EXPERIMENT\s*=\s*.*$',
        'SELECTED_EXPERIMENT = "{}"'.format(experiment),
        text,
        count=1,
        flags=re.M,
    )
    text, n2 = re.subn(
        r'^SELECTED_SEED\s*=\s*.*$',
        "SELECTED_SEED = {}".format(int(seed)),
        text,
        count=1,
        flags=re.M,
    )
    if not (n1 and n2):
        raise RuntimeError("selection.py 里找不到 SELECTED_EXPERIMENT / SELECTED_SEED 定义行")

    if mode:
        text, n3 = re.subn(
            r'^OVERRIDES\s*=\s*.*$',
            'OVERRIDES = {{"mode": "{}"}}'.format(mode),
            text,
            count=1,
            flags=re.M,
        )
        if not n3:
            raise RuntimeError("selection.py 里找不到 OVERRIDES 定义行")

    path.write_text(text, encoding="utf-8")
    return path


# -------------------------------------------------------------------- resolve
def _config_for_experiment(root: Path, experiment: str) -> Path:
    cfg_path = root / "configs" / "exp_{}.json".format(experiment)
    if not cfg_path.exists():
        available = ", ".join(sorted(p.stem[4:] for p in (root / "configs").glob("exp_*.json")))
        raise RuntimeConfigError(
            "找不到实验 {!r} 的配置（{}）。\n"
            "可选: {}\n"
            "请修改 complete/selection.py 里的 SELECTED_EXPERIMENT。".format(experiment, cfg_path.name, available)
        )
    return cfg_path


def resolve(
    root: str | Path,
    seed_override: Optional[int] = None,
    config_path: Optional[str | Path] = None,
) -> RunContext:
    """确定 (配置, 种子, run 目录)。"""
    root = Path(root).resolve()
    selection = read_selection(root)

    source = ""
    cfg_path: Optional[Path] = None
    seed: int = int(selection.get("seed") or 0)

    if config_path is not None:
        p = Path(config_path)
        cfg_path = p if p.is_absolute() else (root / p)
        source = "函数参数 config_path"
    elif os.environ.get("COMPLETE_CONFIG"):
        p = Path(os.environ["COMPLETE_CONFIG"])
        cfg_path = p if p.is_absolute() else (root / p)
        source = "环境变量 COMPLETE_CONFIG"
    elif selection.get("experiment"):
        cfg_path = _config_for_experiment(root, str(selection["experiment"]))
        source = "complete/selection.py（SELECTED_EXPERIMENT）"
    else:
        raise RuntimeConfigError(
            "没有选择实验。\n"
            "请打开 complete/selection.py，把 SELECTED_EXPERIMENT 设为 "
            "\"main_hhppo\" / \"single_hppo\" / \"multi_ppo\" 之一。"
        )

    if os.environ.get("COMPLETE_SEED") not in (None, ""):
        seed = int(os.environ["COMPLETE_SEED"])
    if seed_override is not None:
        seed = int(seed_override)

    overrides: Dict[str, Any] = dict(selection.get("overrides") or {})
    cfg = load_config(cfg_path, overrides=overrides or None)
    cfg["seed"] = seed

    env_run = os.environ.get("COMPLETE_RUN_DIR")
    run_dir = Path(env_run).resolve() if env_run else results_mod.run_dir(cfg, seed)

    return RunContext(cfg=cfg, cfg_path=Path(cfg_path), seed=seed, run_dir=run_dir, source=source)
