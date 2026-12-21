# -*- coding: utf-8 -*-
"""E13 辅助：把当前三个阶段的批测结果按阈值归档，并汇总成表。

用法（每跑完一个阈值）:
    python tools/e13_archive.py 0.03
    python tools/e13_summary.py
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "results" / "main_hhppo" / "test" / "seed0"
SRC = {
    "catch": TEST / "test_log" / "catch_ground_success_rates.json",
    "tai": TEST / "test_log" / "tai_ground_success_rates.json",
    "upper": TEST / "logs" / "full_climb_test_result.json",
}
OUT = TEST / "e13"


def archive(tag: str) -> None:
    dst = OUT / f"thr_{tag}"
    dst.mkdir(parents=True, exist_ok=True)
    for stage, path in SRC.items():
        if not path.exists():
            print(f"  [skip] {stage}: 无结果文件")
            continue
        shutil.copyfile(path, dst / f"{stage}.json")
        print(f"  [ok]   {stage} -> {dst / (stage + '.json')}")
    print(f"已归档到 {dst}")


def summary() -> None:
    if not OUT.exists():
        print("还没有归档数据")
        return
    rows = []
    for d in sorted(OUT.glob("thr_*")):
        tag = d.name.replace("thr_", "")
        row = {"thr": tag}
        for stage in ("catch", "tai"):
            f = d / f"{stage}.json"
            if f.exists():
                data = json.load(open(f, encoding="utf-8"))
                rates = [float(x["success_rate"]) for x in data]
                row[stage] = sum(rates) / len(rates) if rates else None
                row[stage + "_n"] = len(rates)
        f = d / "upper.json"
        if f.exists():
            data = json.load(open(f, encoding="utf-8"))
            if data and "stairs_climbed" in data[0]:
                # 整链测试格式，不是上层阶段的批测结果，E13 里不适用
                row["upper"] = None
                row["upper_n"] = 0
            else:
                rates = [float(x.get("success_rate", 0.0)) for x in data]
                row["upper"] = sum(rates) / len(rates) if rates else None
                row["upper_n"] = len(rates)
        rows.append(row)

    print("\n阈值敏感性（各阶段平均成功率）")
    print(f"{'阈值':<8}{'抓取':<10}{'踏步':<10}{'上层':<10}")
    for r in rows:
        def fmt(k):
            v = r.get(k)
            return f"{v:.3f}(n={r.get(k+'_n','-')})" if v is not None else "-"
        print(f"{r['thr']:<8}{fmt('catch'):<10}{fmt('tai'):<10}{fmt('upper'):<10}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary()
    elif len(sys.argv) > 1:
        archive(sys.argv[1])
        summary()
    else:
        print(__doc__)
        summary()
