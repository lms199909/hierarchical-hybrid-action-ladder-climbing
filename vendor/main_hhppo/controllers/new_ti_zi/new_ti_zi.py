"""Webots Supervisor 控制器（shim）。

世界文件里仍然引用 ``new_ti_zi``，所以文件名保持不变；
真正的复位逻辑统一在 ``complete/supervisor.py``，三套 vendor 共用一份。

与原实现的差异：
1. 种子从 ``<run_dir>/seed.txt`` 读取（跨进程一致），原实现每次都重新随机；
2. 每次复位的位姿写入 ``poses.jsonl``（原实现只写最后一次 robot_pos.txt）；
3. resetFlag / robot_pos 路径不再写死为 D 盘绝对路径。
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
