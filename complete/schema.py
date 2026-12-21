"""统一结果格式。

三套方法原本各写各的 JSON（字段名、层级、口径都不同），没法直接进同一张表。
这里定义一个最小公共格式，所有适配器都把厂商输出**转换**成它，统计只认它。
"""
from __future__ import annotations

import datetime
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional

STAGES = ("decision", "catch", "tai", "upper", "full_climb")


class ResultError(ValueError):
    pass


@dataclass
class Result:
    """一次评估的原子记录（通常 = 一个模型 × 一个阶段 × 一个种子）。"""

    method: str
    stage: str
    seed: int
    episodes: int
    successes: int
    success_rate: Optional[float] = None
    config_hash: str = ""
    model_path: str = ""
    duration_s: Optional[float] = None
    timestamp: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ResultError(f"未知阶段 {self.stage!r}，可选 {list(STAGES)}")
        if self.episodes <= 0:
            raise ResultError("episodes 必须为正")
        if not (0 <= self.successes <= self.episodes):
            raise ResultError(f"successes={self.successes} 超出 [0, {self.episodes}]")
        if self.success_rate is None:
            self.success_rate = self.successes / self.episodes
        if not self.timestamp:
            self.timestamp = datetime.datetime.now().isoformat(timespec="seconds")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Result":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        payload = {k: v for k, v in raw.items() if k in known}
        extra = dict(raw.get("extra") or {})
        for k, v in raw.items():
            if k not in known:
                extra.setdefault(k, v)
        payload["extra"] = extra
        return cls(**payload)

    def is_consistent(self, tol: float = 1e-6) -> bool:
        """自检：率与计数是否一致（防止转换时把分母搞错）。"""
        if self.success_rate is None:
            return True
        return abs(self.success_rate - self.successes / self.episodes) <= tol


def dumps(records) -> str:
    return json.dumps([r.to_dict() if isinstance(r, Result) else r for r in records],
                      ensure_ascii=False, indent=2)
