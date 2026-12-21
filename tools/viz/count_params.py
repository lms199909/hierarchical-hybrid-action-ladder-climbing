# -*- coding: utf-8 -*-
"""网络结构与参数统计（需在有 torch 的解释器下运行）。

用法（Webots 自带解释器）:
    D:\Anaconda\envs\Webots\python.exe tools\viz\count_params.py
输出: figures/param_counts.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vendor" / "main_hhppo"))

import torch  # noqa: E402
from python_scripts.PPO.hppo.hppo_01 import HPPO  # noqa: E402
from python_scripts.PPO.hppo.hppo import HPPO as DecisionHPPO  # noqa: E402


def count(module):
    return sum(p.numel() for p in module.parameters())


def main():
    rows = []
    for name, servos, state in (("catch", 2, 19), ("tai", 3, 28), ("upper", 2, 15)):
        img = HPPO(num_servos=servos, state_dim=state, use_image_input=True)
        noimg = HPPO(num_servos=servos, state_dim=state, use_image_input=False)
        rows.append({
            "stage": name, "servos": servos, "state_dim": state,
            "params_with_image": count(img.policy),
            "params_no_image": count(noimg.policy),
        })
    dec = DecisionHPPO(num_servos=1, state_dim=8, use_image_input=False, num_actions=3)
    rows.append({"stage": "decision", "servos": 1, "state_dim": 8,
                 "params_with_image": count(dec.policy),
                 "params_no_image": count(dec.policy)})

    out = ROOT / "figures" / "param_counts.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for r in rows:
        print("%-9s servos=%d state=%2d  带图像 %8.3f M  无图像 %8.3f M  (图像占 %.1f%%)"
              % (r["stage"], r["servos"], r["state_dim"],
                 r["params_with_image"] / 1e6, r["params_no_image"] / 1e6,
                 100 * (1 - r["params_no_image"] / max(1, r["params_with_image"]))))
    print("已保存", out)


if __name__ == "__main__":
    main()
