"""模型保存自检：训练开始前确认"checkpoint 真的写得进去"。

为什么需要它
------------
厂商代码里的 ``safe_save_checkpoint`` 会吞掉异常，只在控制台打一行
``模型保存失败: ...``。一旦这里出问题，训练可以正常跑几十小时，结束时却一个模型都没有。

所以本模块在**训练前**做四项检查，把结果同时写进控制台和 ``logs/controller.log``：

1. 目录存在（四个阶段各一个）；
2. 目录可写（写一个纯文本探针，不依赖 torch）；
3. 磁盘剩余空间（低于 1 GB 直接警告）；
4. **torch 序列化往返**（``torch.save`` → ``torch.load`` → 比对），这是真正会失败的那一步。

任何一项失败，控制器会中止训练（exit code 4），避免白跑。
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MIN_FREE_GB = 1.0
PROBE_NAME = "_save_probe.ckpt"


class CheckpointSelfCheckError(RuntimeError):
    """自检失败，继续训练没有意义。"""


def _free_gb(path: Path) -> Optional[float]:
    try:
        usage = shutil.disk_usage(str(path))
        return usage.free / (1024 ** 3)
    except Exception:
        return None


def _probe_text(directory: Path) -> Tuple[bool, str]:
    """纯文本探针：不依赖 torch，验证路径/权限/长度。"""
    target = directory / "_text_probe.txt"
    try:
        target.write_text("probe", encoding="utf-8")
        got = target.read_text(encoding="utf-8")
        target.unlink()
        if got != "probe":
            return False, "读回内容不一致"
        return True, "ok"
    except Exception as exc:  # noqa: BLE001
        return False, "{}: {}".format(type(exc).__name__, exc)


def _probe_torch(directory: Path) -> Tuple[bool, str]:
    """检查 torch 存取是否可用。

    分两步，因为两者可能不一致：

    1. **原生** ``torch.save(path)``：中文路径上常报
       ``RuntimeError: Parent directory ... does not exist``（C++ 层用窄字符路径）；
    2. **内存中转**：``torch.save`` 到 ``BytesIO`` 再 ``write_bytes`` —— 正式保存用的就是这条。

    只要第 2 步可用，就算通过，并在说明里注明原生路径的失败原因。
    """
    try:
        import io

        import torch
    except Exception as exc:  # noqa: BLE001
        return False, "torch 不可用（{}），无法训练".format(exc)

    payload = {"probe": torch.zeros(4), "meta": {"ok": True}}
    native_ok, native_why = False, ""
    native_target = directory / "_native_probe.ckpt"
    try:
        torch.save(payload, str(native_target))
        native_ok = True
    except Exception as exc:  # noqa: BLE001
        native_why = "{}: {}".format(type(exc).__name__, exc)
    finally:
        try:
            native_target.unlink()
        except Exception:
            pass

    target = directory / PROBE_NAME
    try:
        buf = io.BytesIO()
        torch.save(payload, buf)
        data = buf.getvalue()
        target.write_bytes(data)
        back = torch.load(io.BytesIO(data), map_location="cpu")
        if float(back["probe"].sum()) != 0.0 or not back.get("meta", {}).get("ok"):
            return False, "内存中转读回内容不一致"
    except Exception as exc:  # noqa: BLE001
        return False, "内存中转失败 —— {}: {}".format(type(exc).__name__, exc)
    finally:
        try:
            target.unlink()
        except Exception:
            pass

    if native_ok:
        return True, "ok（原生路径可用）"
    return True, "ok（原生 torch.save 不可用：{}；已改用内存中转）".format(native_why)


def run(root: Path, checkpoint_root: Path, out_log: Optional[Any] = None) -> Dict[str, Any]:
    """执行自检，返回报告。``out_log`` 是 ``complete.logs.log`` 那样的打印函数。"""
    emit = out_log or (lambda msg: print(msg, flush=True))

    checkpoint_root = Path(checkpoint_root)
    report: Dict[str, Any] = {"root": str(checkpoint_root), "dirs": [], "ok": True, "reasons": []}

    emit("[checkpoint] ===== 模型保存自检 =====")
    emit("[checkpoint] 目标根目录: {}".format(checkpoint_root))

    free = _free_gb(checkpoint_root.parent if checkpoint_root.parent.exists() else root)
    if free is not None:
        report["free_gb"] = round(free, 2)
        status = "ok" if free >= MIN_FREE_GB else "空间不足"
        emit("[checkpoint] 磁盘剩余: {:.2f} GB  ({})".format(free, status))
        if free < MIN_FREE_GB:
            report["ok"] = False
            report["reasons"].append("磁盘剩余不足 {:.1f} GB".format(MIN_FREE_GB))

    subdirs: List[Path] = []
    if checkpoint_root.exists():
        subdirs = sorted(p for p in checkpoint_root.iterdir() if p.is_dir())
    if not subdirs:
        subdirs = [checkpoint_root]
        try:
            checkpoint_root.mkdir(parents=True, exist_ok=True)
        except Exception as exc:  # noqa: BLE001
            emit("[checkpoint] 无法创建 {}: {}".format(checkpoint_root, exc))
            report["ok"] = False
            report["reasons"].append("无法创建 checkpoint 根目录")

    for d in subdirs:
        item = {"dir": str(d), "exists": d.exists(), "text": None, "torch": None}
        if not d.exists():
            try:
                d.mkdir(parents=True, exist_ok=True)
            except Exception as exc:  # noqa: BLE001
                item["text"] = (False, "无法创建目录: {}".format(exc))
                report["ok"] = False
                report["reasons"].append("{} 无法创建".format(d.name))
                report["dirs"].append(item)
                emit("[checkpoint]  {}  创建失败".format(d.name))
                continue

        ok_text, why_text = _probe_text(d)
        item["text"] = [ok_text, why_text]
        if not ok_text:
            report["ok"] = False
            report["reasons"].append("{} 不可写: {}".format(d.name, why_text))

        ok_torch, why_torch = _probe_torch(d)
        item["torch"] = [ok_torch, why_torch]
        if not ok_torch:
            report["ok"] = False
            report["reasons"].append("{} torch 保存失败: {}".format(d.name, why_torch))

        mark = "ok" if (ok_text and ok_torch) else "失败"
        emit("[checkpoint]  {:<34} 写入={}  torch={}  → {}".format(
            d.name, "ok" if ok_text else "失败", "ok" if ok_torch else "失败", mark))
        report["dirs"].append(item)

    if report["ok"]:
        emit("[checkpoint] 结论: 通过（{} 个目录都可正常保存）".format(len(report["dirs"])))
    else:
        emit("[checkpoint] 结论: 失败 —— 继续训练不会产生任何模型")
        for why in report["reasons"]:
            emit("[checkpoint]    - {}".format(why))

    # 报告落盘，便于事后核对
    try:
        out = Path(root) / "logs" / "checkpoint_selfcheck.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass

    return report


def ensure_or_raise(root: Path, checkpoint_root: Path, out_log: Optional[Any] = None) -> Dict[str, Any]:
    report = run(root, checkpoint_root, out_log)
    if not report["ok"]:
        raise CheckpointSelfCheckError(
            "checkpoint 自检未通过：\n  " + "\n  ".join(report["reasons"])
        )
    return report
