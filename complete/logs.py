"""控制台 + 文件双通道日志。

为什么需要它：Webots 捕获控制器 stdout 的方式在不同版本/平台下不一致，
**stdout 是管道时 Python 默认块缓冲**，进程被强杀时缓冲区会丢——表现就是
"Webots 控制台什么都没有"。所以关键节点同时写一份文件到 ``<工程根>/logs/``，
控制台看不到时还能查文件。
"""
from __future__ import annotations

import datetime
import os
from pathlib import Path
from typing import Optional

_ROOT: Optional[Path] = None


def set_root(root: str | Path) -> None:
    global _ROOT
    try:
        _ROOT = Path(root).resolve()
    except Exception:
        _ROOT = None


def log_path(component: str) -> Optional[Path]:
    if _ROOT is None:
        return None
    try:
        d = _ROOT / "logs"
        d.mkdir(parents=True, exist_ok=True)
        return d / "{}.log".format(component)
    except Exception:
        return None


def log(msg: str, component: str = "controller") -> None:
    """打印到控制台（强制 flush）并追加到 logs/<component>.log。"""
    text = str(msg)
    try:
        print(text, flush=True)
    except Exception:
        pass
    path = log_path(component)
    if path is None:
        return
    try:
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with path.open("a", encoding="utf-8") as fh:
            fh.write("[{}] {}\n".format(stamp, text))
    except Exception:
        pass


def banner(msg: str, component: str = "controller") -> None:
    log("=" * 64, component)
    log(msg, component)
    log("=" * 64, component)
