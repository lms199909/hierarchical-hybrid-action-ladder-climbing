"""独立汇总脚本：把 results/ 下的 jsonl 变成论文可用的表。

用法::

    python tools/aggregate.py --results results --out tables
    python tools/aggregate.py --results results --per-seed      # 额外输出逐种子明细

输出
----
* ``tables/main_table.md``   —— 跨种子均值±std + Wilson CI（贴进论文）
* ``tables/main_table.csv``  —— 同上，机读
* ``tables/per_seed.md``     —— 逐种子明细（可选），用于检查种子间波动
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from complete import results as results_mod, stats  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="汇总实验结果")
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--out", default=str(ROOT / "tables"))
    parser.add_argument("--per-seed", action="store_true", help="额外输出逐种子明细")
    args = parser.parse_args(argv)

    records = results_mod.load_results(args.results)
    if not records:
        print("没有找到结果: {}".format(args.results))
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = stats.aggregate([r.to_dict() for r in records])
    table = stats.format_markdown_table(rows)
    (out_dir / "main_table.md").write_text(table + "\n", encoding="utf-8")

    header = "method,stage,runs,seeds,episodes_total,successes_total,mean,std,ci_low,ci_high,pooled"
    lines = [header]
    for r in rows:
        lines.append(
            "{method},{stage},{runs},{seeds},{episodes_total},{successes_total},{mean:.6f},{std:.6f},{ci_low:.6f},{ci_high:.6f},{pooled:.6f}".format(
                method=r["method"],
                stage=r["stage"],
                runs=r["runs"],
                seeds="|".join(str(s) for s in r["seeds"]),
                episodes_total=r["episodes_total"],
                successes_total=r["successes_total"],
                mean=r["mean"],
                std=r["std"],
                ci_low=r["ci_low"],
                ci_high=r["ci_high"],
                pooled=r["pooled"],
            )
        )
    (out_dir / "main_table.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(table)

    if args.per_seed:
        by_seed = {}
        for r in records:
            by_seed.setdefault((r.method, r.stage), []).append(r)
        lines = ["| 方法 | 阶段 | 种子 | 回合 | 成功 | 成功率 |", "|---|---|---|---|---|---|"]
        for (method, stage), recs in sorted(by_seed.items()):
            for r in sorted(recs, key=lambda x: x.seed):
                lines.append(
                    "| {} | {} | {} | {} | {} | {:.1f}% |".format(
                        method, stage, r.seed, r.episodes, r.successes, 100.0 * r.success_rate
                    )
                )
        (out_dir / "per_seed.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n逐种子明细 -> {}".format(out_dir / "per_seed.md"))

    print("\n已写入: {} , {}".format(out_dir / "main_table.md", out_dir / "main_table.csv"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
