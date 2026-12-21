"""结果落盘与读取。

每次运行一个目录：``results/<experiment>/<mode>/seed<k>/``，里面

* ``results.jsonl`` —— 统一格式的原子记录（一行一条，追加写，不怕中断）；
* ``summary.json``   —— 按阶段汇总（成功率、CI）；
* ``run_meta.json``  —— 配置快照 + 种子 + 时间，保证"这条数据是怎么来的"可追溯。
"""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from . import stats
from .config import PROJECT_ROOT
from .schema import Result

RESULTS_DIRNAME = "results"


def results_root(cfg: Optional[Dict[str, Any]] = None) -> Path:
    rel = "results"
    if cfg:
        rel = (cfg.get("paths") or {}).get("results", "results")
    return (PROJECT_ROOT / rel).resolve()


def run_dir(cfg: Dict[str, Any], seed: int) -> Path:
    return results_root(cfg) / str(cfg["experiment"]) / str(cfg["mode"]) / f"seed{int(seed)}"


def ensure_run_dirs(path: Path) -> Dict[str, Path]:
    """建好标准子目录：ckpt / logs / state / photo。"""
    subs = {
        "root": path,
        "ckpt": path / "ckpt",
        "logs": path / "logs",
        "state": path / "state",
        "photo": path / "photo",
    }
    for p in subs.values():
        p.mkdir(parents=True, exist_ok=True)
    # Supervisor 与控制器通过这两个文件握手，必须先存在
    for name in ("resetFlag.txt", "resetFlag1.txt"):
        f = subs["state"] / name
        if not f.exists():
            f.write_text("1", encoding="utf-8")
    return subs


def write_meta(run_path: Path, cfg: Dict[str, Any], seed: int) -> Path:
    payload = {
        "experiment": cfg.get("experiment"),
        "method": cfg.get("method"),
        "mode": cfg.get("mode"),
        "seed": int(seed),
        "config_hash": cfg.get("_hash"),
        "config_source": cfg.get("_source"),
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    path = run_path / "run_meta.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def append_result(run_path: Path, result: Result) -> Path:
    path = run_path / "results.jsonl"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
    return path


def load_results(source: str | Path) -> List[Result]:
    """从目录、``.jsonl`` 或 ``.json`` 读结果。"""
    path = Path(source)
    records: List[Result] = []

    if path.is_dir():
        for f in sorted(path.rglob("results.jsonl")):
            records.extend(_read_jsonl(f))
        return records

    if path.suffix == ".jsonl":
        return _read_jsonl(path)
    if path.suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "records" in raw:
            raw = raw["records"]
        for item in raw:
            records.append(Result.from_dict(item))
        return records

    raise FileNotFoundError(f"找不到结果: {path}")


def _read_jsonl(path: Path) -> List[Result]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(Result.from_dict(json.loads(line)))
    return out


def write_summary(run_path: Path, records: Iterable[Result]) -> Path:
    """按阶段汇总并写 ``summary.json`` —— 单个 seed 的视角。"""
    rows = stats.aggregate([r.to_dict() for r in records])
    payload = {"run": str(run_path), "stages": rows}
    path = run_path / "summary.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def collect_all(root: Optional[str | Path] = None) -> List[Result]:
    return load_results(root or results_root())
