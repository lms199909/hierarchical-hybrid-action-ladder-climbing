"""绕开 PyTorch 在 Windows 上对非 ASCII 路径的限制。

问题
----
工程路径含中文时，``torch.save(obj, "E:\\...\\机器人\\...\\a.ckpt")`` 会抛：

    RuntimeError: Parent directory E:\\...\\model_path_catch_PPO_h does not exist.

但目录其实是存在的、Python 自己 ``open()`` 也能写——因为 ``torch.save`` 底层的
``PyTorchFileWriter`` 用窄字符（ANSI/GBK）路径打开文件，中文字节被曲解了。

做法
----
先 ``torch.save`` 到内存 ``BytesIO``，再用 Python 的 ``write_bytes`` 落盘。
``torch.load`` 不受影响（它走 Python 的 ``open()``），但这里也提供对称的包装。
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

MIN_BYTES = 1024  # 真实 checkpoint 不可能小于 1 KB


class TorchIOError(RuntimeError):
    pass


def dumps(obj: Any) -> bytes:
    """把对象序列化成字节串（不落盘，因此不涉及路径）。"""
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        raise TorchIOError("torch 不可用: {}".format(exc))
    buf = io.BytesIO()
    try:
        torch.save(obj, buf)
    except Exception as exc:  # noqa: BLE001
        raise TorchIOError("torch.save 到内存失败（{}）: {}".format(type(exc).__name__, exc))
    return buf.getvalue()


def save(obj: Any, path: str | Path) -> Path:
    """序列化后写文件；返回路径。失败抛 :class:`TorchIOError`。"""
    target = Path(path)
    try:
        data = dumps(obj)
    except TorchIOError:
        raise
    if len(data) < MIN_BYTES:
        raise TorchIOError("序列化结果只有 {} 字节，疑似异常".format(len(data)))

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    except Exception as exc:  # noqa: BLE001
        raise TorchIOError("写文件失败（{}）: {}".format(type(exc).__name__, exc))

    try:
        size = target.stat().st_size
    except Exception as exc:  # noqa: BLE001
        raise TorchIOError("写完后取大小失败: {}".format(exc))
    if size != len(data):
        raise TorchIOError("写入不完整：期望 {} 字节，实际 {}".format(len(data), size))
    return target


def load(path: str | Path, map_location: Any = "cpu") -> Any:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        raise TorchIOError("torch 不可用: {}".format(exc))
    data = Path(path).read_bytes()
    return torch.load(io.BytesIO(data), map_location=map_location)


def native_save_works(directory: Path) -> tuple:
    """探测原生 ``torch.save(path)`` 是否可用（用于诊断，不用于正式保存）。

    返回 ``(ok, 说明)``。在中文路径上通常返回 False —— 这正是要绕开的原因。
    """
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return False, "torch 不可用: {}".format(exc)

    target = Path(directory) / "_native_probe.ckpt"
    try:
        torch.save({"probe": torch.zeros(2)}, str(target))
        return True, "原生路径写入可用"
    except Exception as exc:  # noqa: BLE001
        return False, "{}: {}".format(type(exc).__name__, exc)
    finally:
        try:
            target.unlink()
        except Exception:
            pass
