"""Webots Supervisor 控制器（shim）。

世界文件里仍然引用 ``new_ti_zi``，所以文件名保持不变；
真正的复位逻辑统一在 ``complete/supervisor.py``，三套 vendor 共用一份。

注：原文件里引用了 10 根横档节点（Ⅰ–Ⅹ）并计算了一个从未使用的
``a = np.random.uniform(0.015, 0.02)``——这是"随机梯级间距"未完成实现的痕迹。
现在横档几何固定，若要实现随机间距，应在 supervisor 里改这些 DEF 的 translation。
"""
import os
import sys


def _project_root():
    env = os.environ.get("COMPLETE_ROOT")
    if env and os.path.isdir(env):
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, "..", "..", "..", ".."))


_ROOT = _project_root()
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from complete.supervisor import main  # noqa: E402

if __name__ == "__main__":
    main()
