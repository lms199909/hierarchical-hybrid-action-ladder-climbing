"""Webots Supervisor 控制器（本工程自带的 copy）。

世界的搜索路径是「<project>/controllers/<name>」，本工程的世界放在
``Complete_Project/worlds/``，所以这里也要有一份同名的 ``new_ti_zi``。
实现见 ``complete/supervisor.py``。
"""
import os
import sys


def _project_root():
    env = os.environ.get("COMPLETE_ROOT")
    if env and os.path.isdir(env):
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, "..", ".."))


_ROOT = _project_root()
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from complete.supervisor import main  # noqa: E402

if __name__ == "__main__":
    main()
