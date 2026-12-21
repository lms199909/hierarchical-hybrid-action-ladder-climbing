"""checkpoint 读写 + 模型清单。

为什么不用厂商的 ``safe_save_checkpoint``
------------------------------------------
它会把异常吞成一行 ``模型保存失败: ...``，导致"训练跑完、模型全无"。这里：

* 保存失败会**抛出明确异常**并带完整栈；
* 成功后把条目写进 ``results/<exp>/models.json``（模型清单），
  记录 **哪个文件 / 第几回合 / 属于哪个阶段 / 验证成功率**，
  解决"半年后不知道当时为什么选这个模型"的问题。
"""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


class CheckpointSaveError(RuntimeError):
    """模型保存失败（一定是硬错误，不允许静默跳过）。"""


def save_agent(agent, path: str | Path) -> Path:
    """保存一个智能体（policy + optimizer + episode 元信息）。

    用 :mod:`complete.torch_io` 写入（序列化到内存再落盘），绕开 PyTorch 在中文路径上
    的原生写入缺陷；失败时抛异常而不是打印一行就算了。
    """
    from . import torch_io

    target = Path(path)
    payload = {
        "policy": agent.policy.state_dict(),
        "episode": int(getattr(agent, "_episode", 0) or 0),
        "saved_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    for attr, key in (("optimizer", "optimizer"), ("optimizer_c", "optimizer_c"), ("optimizer_v", "optimizer_v")):
        opt = getattr(agent, attr, None)
        if opt is not None and hasattr(opt, "state_dict"):
            try:
                payload[key] = opt.state_dict()
            except Exception:
                pass

    try:
        torch_io.save(payload, target)
    except torch_io.TorchIOError as exc:
        raise CheckpointSaveError(str(exc))

    size_mb = target.stat().st_size / 1048576
    if size_mb < 0.01:
        raise CheckpointSaveError("保存后的文件只有 {:.3f} MB，疑似写空".format(size_mb))
    return target


# --------------------------------------------------------------------- 清单
def manifest_path(root: str | Path, experiment: str) -> Path:
    return Path(root) / "results" / experiment / "models.json"


def load_manifest(root: str | Path, experiment: str) -> Dict[str, Any]:
    path = manifest_path(root, experiment)
    if not path.exists():
        return {"experiment": experiment, "models": []}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"experiment": experiment, "models": []}


def append_entry(
    root: str | Path,
    experiment: str,
    stage: str,
    model_path: str | Path,
    episode: int,
    seed: int,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """把一次保存记进清单（同 stage+episode+seed 的旧条目会被覆盖）。"""
    data = load_manifest(root, experiment)
    key = (stage, int(episode), int(seed))
    data["models"] = [
        m for m in data.get("models", [])
        if (m.get("stage"), int(m.get("episode", -1)), int(m.get("seed", -1))) != key
    ]
    entry = {
        "stage": stage,
        "episode": int(episode),
        "seed": int(seed),
        "path": str(model_path),
        "size_mb": round(Path(model_path).stat().st_size / 1048576, 2) if Path(model_path).exists() else None,
        "saved_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    if extra:
        entry.update(extra)
    data["models"].append(entry)
    data["models"].sort(key=lambda m: (m.get("stage", ""), int(m.get("episode", 0)), int(m.get("seed", 0))))

    path = manifest_path(root, experiment)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def best_model(data: Dict[str, Any], stage: str, seed: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """按 ``val_success`` 取该阶段最优；没有验证值则退回 episode 最大。"""
    cands = [m for m in data.get("models", []) if m.get("stage") == stage]
    if seed is not None:
        cands = [m for m in cands if int(m.get("seed", -1)) == int(seed)]
    if not cands:
        return None
    scored = [m for m in cands if m.get("val_success") is not None]
    if scored:
        return max(scored, key=lambda m: (float(m["val_success"]), int(m.get("episode", 0))))
    return max(cands, key=lambda m: int(m.get("episode", 0)))
