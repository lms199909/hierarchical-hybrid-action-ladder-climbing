"""按验证成功率挑选模型，供下一阶段（或整链测试）使用。

为什么要单独的选模步骤
----------------------
"训练完就取最新 checkpoint"和"取测试成功率最高"这两种做法都不严谨：

* 取最新：不看质量；
* 取测试最高：等于用测试集做模型选择，报出去的数字偏乐观（best-of-N 偏差）。

这里的做法：从各阶段的批测 JSON 里读 **验证集** 成功率（约定文件名带 ``val``，
没有则退回全部），按固定规则排序，输出 top-k 和一份可直接被训练读取的
``results/<exp>/selected.json``。

用法::

    python tools/select_best.py --exp main_hhppo --stage catch --top 3
    python tools/select_best.py --exp main_hhppo --all-stages
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STAGE_FILE = {
    "decision": "decision_model_success_rates",
    "catch": "catch_ground_success_rates",
    "tai": "tai_ground_success_rates",
    "upper": "upper_grasp_model_success_rates",
}


def load_rates(path: Path) -> List[Dict[str, Any]]:
    """兼容两种厂商格式，返回 [{"model":..., "episodes":..., "success_rate":...}]。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: List[Dict[str, Any]] = []
    if isinstance(raw, dict):
        rates = raw.get("success_rate") or []
        nums = raw.get("episode_num") or list(range(len(rates)))
        for i, r in enumerate(rates):
            out.append({
                "model": str(nums[i]) if i < len(nums) else str(i),
                "episodes": None,
                "success_rate": float(r),
            })
    elif isinstance(raw, list):
        for e in raw:
            if isinstance(e, dict) and "success_rate" in e:
                out.append({
                    "model": str(e.get("model_path", "")),
                    "episodes": e.get("episodes"),
                    "success_rate": float(e["success_rate"]),
                })
    return out


def _stage_of(name: str) -> Optional[str]:
    """从文件名判断属于哪个阶段（顺序很重要：先判 upper，再 tai，最后 catch）。"""
    low = name.lower()
    if "decision" in low:
        return "decision"
    if "upper" in low:
        return "upper"
    if "tai" in low:
        return "tai"
    if "catch" in low or "grasp" in low:
        return "catch"
    return None


def find_rate_files(exp_root: Path, stage: str) -> List[Path]:
    """找出该阶段的批测文件；文件名里带 ``val`` 的（验证集）优先。"""
    cands = [
        p for p in exp_root.rglob("*success_rates*.json")
        if _stage_of(p.name) == stage
    ]
    val = [p for p in cands if "val" in p.name.lower()]
    return val if val else cands


def rank(items: List[Dict[str, Any]], top: int) -> List[Dict[str, Any]]:
    """按成功率降序；成功率相同则**回合数多者**优先（训练更充分）。"""
    def key(it):
        return (-float(it.get("success_rate", 0.0)), -int(it.get("episodes") or 0))

    ranked = sorted(items, key=key)
    for i, it in enumerate(ranked, start=1):
        it["rank"] = i
    return ranked[:top]


def _rel(path: Path) -> str:
    """尽量给相对路径；跨盘/跨目录时退回绝对路径。"""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def select(exp_root: Path, stage: str, top: int = 3) -> Dict[str, Any]:
    files = find_rate_files(exp_root, stage)
    if not files:
        return {"stage": stage, "source": None, "top": [], "note": "没有找到 {} 的批测文件".format(stage)}

    merged: List[Dict[str, Any]] = []
    for f in files:
        try:
            merged.extend(load_rates(f))
        except Exception:
            continue
    chosen = rank(merged, top)
    return {
        "stage": stage,
        "source": _rel(files[-1]) if files else None,
        "candidates": len(merged),
        "top": chosen,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="按成功率挑选模型")
    ap.add_argument("--exp", default="main_hhppo")
    ap.add_argument("--exp-root", default=None,
                    help="指定结果根目录（默认 results/<exp>，可指向历史数据文件夹）")
    ap.add_argument("--stage", default=None, choices=sorted(STAGE_FILE))
    ap.add_argument("--all-stages", action="store_true")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--write", action="store_true", help="写入 <exp-root>/selected.json")
    args = ap.parse_args(argv)

    exp_root = Path(args.exp_root) if args.exp_root else (ROOT / "results" / args.exp)
    stages = sorted(STAGE_FILE) if args.all_stages else [args.stage or "catch"]

    result: Dict[str, Any] = {"experiment": args.exp, "generated_by": "tools/select_best.py", "stages": {}}
    for stage in stages:
        info = select(exp_root, stage, args.top)
        result["stages"][stage] = info
        print("=" * 60)
        print("阶段 {}  候选 {} 个  来源 {}".format(stage, info.get("candidates", 0), info.get("source")))
        if not info["top"]:
            print("  无数据")
            continue
        for it in info["top"]:
            print("  #{rank}  {model}  成功率 {rate}".format(
                rank=it["rank"], model=it["model"], rate=it["success_rate"]))

    if args.write:
        out = exp_root / "selected.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n已写入 {}".format(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
