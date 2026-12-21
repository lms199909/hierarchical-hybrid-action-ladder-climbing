# -*- coding: utf-8 -*-
"""训练过程实时追踪（梯度/权重/损失），供 Web 仪表盘读取。

设计
-----
训练跑在 Webots 控制器进程里，外部无法直接读内存，因此这里做两件事：

1. 挂钩 ``torch.optim.Optimizer.step``：在参数更新前抓取每个参数组的梯度范数、
   权重范数，按模块前缀聚合，写入 ``<trace_dir>/trace.jsonl``（一行一条记录）；
2. 挂钩各 HPPO 的 ``learn`` 方法，为每次更新打上 agent 标签（如 ``HPPO-2s-19d``），
   这样仪表盘能区分四个智能体。

仅在 ``COMPLETE_TRACE=1`` 时启用，默认关闭，避免给训练带来额外开销。
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Dict, Optional

_LOCK = threading.Lock()
_PARAM_NAMES: Dict[int, str] = {}
_STATE = {
    "enabled": False,
    "file": None,
    "every": 1,
    "step": 0,
    "tag": None,
    "max_layers": 12,
}


def _write(record: dict) -> None:
    f = _STATE.get("file")
    if not f:
        return
    with _LOCK:
        with open(f, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")


def _module_key(name: str) -> str:
    """把 ``policy.image_encoder.0.weight`` 归并成 ``image_encoder.0``。"""
    parts = [p for p in name.split(".") if p not in ("policy", "weight", "bias")]
    if len(parts) >= 2:
        return ".".join(parts[:2])
    return parts[0] if parts else name


def _grad_record(optimizer, tag: Optional[str]) -> None:
    groups: Dict[str, float] = {}
    g_total = 0.0
    p_total = 0.0
    for group in optimizer.param_groups:
        for p in group["params"]:
            if p.grad is None:
                continue
            g = float(p.grad.detach().norm().item())
            g_total += g * g
            p_total += float(p.detach().norm().item()) ** 2
            key = _module_key(getattr(p, "_trace_name", "") or "")
            if key:
                groups[key] = groups.get(key, 0.0) + g * g
    if not groups:
        return
    items = sorted(((k, v ** 0.5) for k, v in groups.items()), key=lambda kv: -kv[1])
    items = items[: _STATE["max_layers"]]
    _write({
        "t": round(time.time(), 3),
        "tag": tag or "unknown",
        "step": _STATE["step"],
        "gnorm": round(g_total ** 0.5, 5),
        "pnorm": round(p_total ** 0.5, 4),
        "layers": {k: round(v, 5) for k, v in items},
    })


def _patch_torch() -> bool:
    try:
        import torch
        from python_scripts.PPO.hppo import hppo as hppo_plain
        from python_scripts.PPO.hppo import hppo_01 as hppo_stage
    except Exception as exc:  # noqa: BLE001
        print("[tracing] 无法导入 torch/厂商模型: {}".format(exc))
        return False

    import torch.optim as optim

    def make_step(original_step):
        def step(self, closure=None):
            _STATE["step"] += 1
            do = _STATE["step"] % max(1, int(_STATE["every"])) == 0
            if do:
                for gi, group in enumerate(self.param_groups):
                    for pi, p in enumerate(group["params"]):
                        if not getattr(p, "_trace_name", None):
                            p._trace_name = _PARAM_NAMES.get(id(p), "g{}.p{}".format(gi, pi))
            out = original_step(self, closure)
            if do:
                try:
                    _grad_record(self, _STATE.get("tag"))
                except Exception:  # noqa: BLE001
                    pass
            return out
        step._complete_traced = True
        return step

    patched = 0
    for name in dir(optim):
        cls = getattr(optim, name, None)
        if not isinstance(cls, type) or not issubclass(cls, optim.Optimizer):
            continue
        if "step" not in cls.__dict__:
            continue
        cls.step = make_step(cls.__dict__["step"])
        patched += 1
    if patched == 0:
        print("[tracing] 未找到可挂钩的优化器类")
        return False

    # 给 learn 打标签
    for module in (hppo_plain, hppo_stage):
        cls = getattr(module, "HPPO", None)
        if cls is None or getattr(cls.learn, "_complete_tagged", False):
            continue
        original_learn = cls.learn

        def learn(self, *args, _orig=original_learn, **kwargs):
            try:
                for n, prm in self.policy.named_parameters():
                    _PARAM_NAMES[id(prm)] = "policy." + n
            except Exception:  # noqa: BLE001
                pass
            prev = _STATE.get("tag")
            _STATE["tag"] = "HPPO-{}s-{}d".format(
                getattr(self, "num_servos", "?"), getattr(self, "state_dim", "?"))
            try:
                return _orig(self, *args, **kwargs)
            finally:
                _STATE["tag"] = prev

        learn._complete_tagged = True  # type: ignore[attr-defined]
        cls.learn = learn
    return True


def enable(trace_dir, every: int = 1, max_layers: int = 12) -> bool:
    """启用追踪；``trace_dir`` 通常是 run 目录下的 ``trace/``。"""
    if _STATE["enabled"]:
        return True
    out = Path(trace_dir)
    out.mkdir(parents=True, exist_ok=True)
    _STATE["file"] = str(out / "trace.jsonl")
    _STATE["every"] = max(1, int(every))
    _STATE["max_layers"] = max(1, int(max_layers))
    if not _patch_torch():
        _STATE["file"] = None
        return False
    _STATE["enabled"] = True
    _write({"t": round(time.time(), 3), "tag": "marker", "step": 0,
            "gnorm": 0.0, "pnorm": 0.0, "layers": {}, "event": "trace_start"})
    return True


def enabled() -> bool:
    return bool(_STATE["enabled"])


def from_env(run_path, cfg=None) -> None:
    """控制器调用：环境变量 COMPLETE_TRACE=1 或配置 train.trace=true 时启用。"""
    flag = os.environ.get("COMPLETE_TRACE", "") in ("1", "true", "True")
    if not flag and isinstance(cfg, dict):
        flag = bool((cfg.get("train") or {}).get("trace"))
    if not flag:
        return
    every = int(os.environ.get("COMPLETE_TRACE_EVERY", "1"))
    ok = enable(Path(run_path) / "trace", every=every)
    print("[tracing] 梯度追踪{}（每 {} 步一条）".format("已启用" if ok else "启用失败", every), flush=True)
