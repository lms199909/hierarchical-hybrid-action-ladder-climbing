"""随机种子：一次设置，三个进程都对齐。

Webots 这套工程有两个进程：
1. **控制器进程**（``complete_controller``）：跑策略、做更新；
2. **Supervisor 进程**（``new_ti_zi``）：负责 ``simulationResetPhysics`` 和初始位姿随机化。

两个进程各自有独立的 ``random`` / ``numpy.random`` 状态。如果只给控制器设种子，
Supervisor 每次复位仍然随机，于是"同种子复现"根本不成立。

所以这里的做法是：控制器把种子写进 ``<run_dir>/seed.txt``，Supervisor 启动时读它，
用 ``np.random.seed(seed)`` 初始化；同时 Supervisor 把每次复位的位姿写进
``<run_dir>/poses.jsonl``，便于事后做复位审计（对应实验卡的 E01）。
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

SEED_FILENAME = "seed.txt"
POSES_FILENAME = "poses.jsonl"


def seed_everything(seed: int, deterministic: bool = True) -> Dict[str, Any]:
    """给当前进程装种子，返回实际生效的框架列表（便于写日志）。

    缺库不报错：``torch`` 只有在真正训练时才需要，统计脚本不必装。
    """
    seed = int(seed)
    applied = {"seed": seed, "frameworks": []}

    os.environ["PYTHONHASHSEED"] = str(seed)  # 必须在解释器启动前生效才有意义，这里主要给子进程继承
    random.seed(seed)
    applied["frameworks"].append("random")

    try:
        import numpy as np

        np.random.seed(seed)
        applied["frameworks"].append("numpy")
    except Exception:  # pragma: no cover - 环境相关
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            applied["frameworks"].append("torch.cuda")
        if deterministic:
            # Webots 侧无法强制确定性；这里只保证 PyTorch 算子层面尽量可复现。
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
            try:
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = True
            except Exception:
                pass
        applied["frameworks"].append("torch")
        applied["deterministic"] = bool(deterministic)
    except Exception:  # pragma: no cover
        pass

    return applied


def write_seed_file(run_dir: str | Path, seed: int) -> Path:
    """把种子写到 run 目录，供 Supervisor 进程读取。"""
    path = Path(run_dir) / SEED_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(int(seed)), encoding="utf-8")
    return path


def read_seed_file(run_dir: str | Path, default: Optional[int] = None) -> Optional[int]:
    """读取 Supervisor 用的种子；读不到就退回 ``default``。"""
    path = Path(run_dir) / SEED_FILENAME
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except Exception:
        return default


def append_pose(run_dir: str | Path, record: Dict[str, Any]) -> None:
    """追加一条复位位姿记录（Supervisor 调用）。"""
    path = Path(run_dir) / POSES_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_poses(run_dir: str | Path) -> list:
    path = Path(run_dir) / POSES_FILENAME
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def pose_statistics(poses: list) -> Dict[str, Any]:
    """复位审计：给出各轴随机范围与均匀性粗查。

    如果 ``x`` 的观测范围远小于配置的 ``±0.075``，通常说明复位没真的生效。
    """
    if not poses:
        return {"count": 0}
    xs = [float(p.get("x", 0.0)) for p in poses]
    ys = [float(p.get("y", 0.0)) for p in poses]
    zs = [float(p.get("z", 0.0)) for p in poses]

    def _range(vals):
        return {"min": min(vals), "max": max(vals), "span": max(vals) - min(vals)}

    return {
        "count": len(poses),
        "x": _range(xs),
        "y": _range(ys),
        "z": _range(zs),
        "unique_x": len(set(round(v, 6) for v in xs)),
    }
