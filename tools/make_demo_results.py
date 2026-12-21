"""生成一份演示结果，用来验证统计链路（不参与正式实验）。

    python tools/make_demo_results.py --out results_demo
    python -m complete stats --results results_demo
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from complete import results as results_mod  # noqa: E402
from complete.schema import Result  # noqa: E402

# 用前面盘点得到的真实量级做演示，方便对照
DEMO = {
    "main_hhppo": {
        "decision": [(0, 95), (1, 93), (2, 97)],
        "catch": [(0, 70), (1, 66), (2, 74)],
        "tai": [(0, 88), (1, 85), (2, 90)],
    },
    "single_hppo": {
        "decision": [(0, 61), (1, 58), (2, 63)],
        "catch": [(0, 49), (1, 52), (2, 47)],
        "tai": [(0, 71), (1, 68), (2, 73)],
    },
    "multi_ppo": {
        "catch": [(0, 46), (1, 45), (2, 47)],
        "tai": [(0, 0), (1, 1), (2, 0)],
    },
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "results_demo"))
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args(argv)

    out = Path(args.out)
    for method, stages in DEMO.items():
        for seed in range(3):
            run = out / method / "test" / "seed{}".format(seed)
            results_mod.ensure_run_dirs(run)
            for stage, triples in stages.items():
                successes = dict((s, k) for s, k in triples).get(seed, 0)
                results_mod.append_result(
                    run, Result(method, stage, seed, args.episodes, successes)
                )
    print("演示数据已写入 {}".format(out))
    print("下一步: python -m complete stats --results {}".format(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
