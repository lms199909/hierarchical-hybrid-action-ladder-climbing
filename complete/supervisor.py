"""Supervisor：复位与初始位姿随机化，并把随机过程变得**可复现、可审计**。

和原工程的三个差别（都是为了让"同种子可复现"真正成立）：

1. 种子从 ``<run_dir>/seed.txt`` 读，由控制器进程写入 —— 两个进程用同一个种子；
2. 每次复位的位姿追加到 ``<run_dir>/poses.jsonl``，事后可以检查随机范围是否真的生效
   （原工程只把最后一次位姿写进 robot_pos.txt，历史全丢）；
3. 复位参数（基准坐标、抖动范围、朝向）走 JSON 配置，不再是散在源码里的魔数。

注意：物理引擎本身没有严格确定性保证，同种子只能保证**随机化序列一致**，
不能保证逐帧完全一致。论文里应表述为"固定种子下的可重复实验"，而不是"bit 级复现"。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_RESET = {
    "base_translation": [-0.0176538, 0.332399, -0.00606099],
    "jitter": {
        "x": [-0.075, 0.075],
        "y": [0.0, 0.0],
        "z": [-0.02, 0.0],
    },
    # 轴角 (x, y, z, theta)：原注释写"四元数"是错的
    "rotation_axis_angle": [0.999989, 0.000865437, 0.00465503, 0.296348],
    "timestep_ms": 32,
    "settle_ms": 100,
}


def _resolve_root() -> str:
    env = os.environ.get("COMPLETE_ROOT")
    if env and os.path.isdir(env):
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, ".."))


def load_reset_config(run_dir: Path) -> Dict[str, Any]:
    cfg = json.loads(json.dumps(DEFAULT_RESET))  # deep copy
    override = os.environ.get("COMPLETE_RESET_JSON")
    if override and os.path.exists(override):
        with open(override, encoding="utf-8") as fh:
            cfg.update(json.load(fh))
    return cfg


def _resolve_root() -> str:
    env = os.environ.get("COMPLETE_ROOT")
    if env and os.path.isdir(env):
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, ".."))


def _log(msg: str) -> None:
    """控制台 + logs/supervisor.log 双写（Webots 控制台偶发吞 stdout）。"""
    try:
        from .logs import log

        log(msg, component="supervisor")
    except Exception:
        print(msg, flush=True)


def _resolve_run_dir() -> Path:
    """没有 COMPLETE_RUN_DIR 时，按 complete/selection.py 推导 run 目录。

    Supervisor 与控制器是两个进程，谁先启动不确定，所以两边都要能独立解析出
    同一个 run 目录；否则会出现"控制器往 A 写 resetFlag、Supervisor 读 B"的僵局。
    """
    env = os.environ.get("COMPLETE_RUN_DIR")
    if env:
        return Path(env)
    try:
        from .runtime import project_root, resolve

        root = project_root(__file__, up=2)  # complete/supervisor.py -> 工程根
        return resolve(root).run_dir
    except Exception as exc:  # noqa: BLE001
        _log("[supervisor] 无法解析 run 目录（{}），退回当前目录".format(exc))
        return Path(".")


class ResetSupervisor:
    """只做一件事：收到 resetFlag=0 就复位 + 随机化 + 记录。"""

    def __init__(self, run_dir: Optional[str] = None):
        from controller import Supervisor  # 仅 Webots 内可用

        self.run_dir = Path(run_dir) if run_dir else _resolve_run_dir()
        (self.run_dir / "state").mkdir(parents=True, exist_ok=True)

        self.cfg = load_reset_config(self.run_dir)
        self.timestep = int(self.cfg.get("timestep_ms", 32))

        self.robot = Supervisor()
        self.node = self.robot.getFromDef("robotis_op2")
        if self.node is None:
            raise RuntimeError("世界文件里找不到 robotis_op2 节点（检查 DEF 名）")
        self.trans_field = self.node.getField("translation")
        self.rot_field = self.node.getField("rotation")

        self.flag_path = self.run_dir / "state" / "resetFlag.txt"
        if not self.flag_path.exists():
            self.flag_path.write_text("1", encoding="utf-8")

        # robot_pos.txt：既写到 run 目录（留档），也写到厂商代码期望的位置（兼容）
        self.robot_pos_paths = [self.run_dir / "state" / "robot_pos.txt"]
        legacy = os.environ.get("COMPLETE_ROBOT_POS")
        if legacy:
            self.robot_pos_paths.append(Path(legacy))

        self.reset_index = 0
        self._seed_rng()

    # ------------------------------------------------------------------
    def _seed_rng(self) -> None:
        import numpy as np

        seed = None
        seed_file = self.run_dir / "seed.txt"
        try:
            if seed_file.exists():
                seed = int(seed_file.read_text(encoding="utf-8").strip())
        except Exception:
            seed = None
        if seed is None:
            seed = int(os.environ.get("COMPLETE_SEED", "0"))
        np.random.seed(seed)
        _log("[supervisor] 随机种子 = {}".format(seed))

    def wait(self, ms: int) -> None:
        start = self.robot.getTime()
        target = start + ms / 1000.0
        while self.robot.getTime() < target:
            self.robot.step(self.timestep)

    def _jitter(self, axis: str) -> float:
        import numpy as np

        lo, hi = self.cfg["jitter"].get(axis, [0.0, 0.0])
        return float(np.random.random() * (hi - lo) + lo)

    def reset(self) -> Dict[str, Any]:
        base = list(self.cfg["base_translation"])
        pose = [base[0] + self._jitter("x"), base[1] + self._jitter("y"), base[2] + self._jitter("z")]

        self.trans_field.setSFVec3f(pose)
        self.wait(int(self.cfg.get("settle_ms", 100)))
        self.rot_field.setSFRotation(list(self.cfg["rotation_axis_angle"]))
        self.wait(int(self.cfg.get("settle_ms", 100)))
        self.trans_field.setSFVec3f(pose)
        self.wait(int(self.cfg.get("settle_ms", 100)))

        text = "{},{},{}".format(pose[0], pose[1], pose[2])
        for path in self.robot_pos_paths:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            except Exception as exc:  # noqa: BLE001
                _log("[supervisor] 写 robot_pos 失败 {}: {}".format(path, exc))

        record = {
            "index": self.reset_index,
            "x": pose[0],
            "y": pose[1],
            "z": pose[2],
            "sim_time": float(self.robot.getTime()),
        }
        self.reset_index += 1
        with (self.run_dir / "poses.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    # ------------------------------------------------------------------
    # [套件修复] 运行期跟踪控制器发布的 run 目录指针（results/_active_run_dir.txt）
    # ------------------------------------------------------------------
    def _pointer_path(self) -> Optional[Path]:
        try:
            root = _resolve_root()
            return Path(root) / "results" / "_active_run_dir.txt"
        except Exception:
            return None

    def _reload_run_dir_if_changed(self) -> None:
        """控制器开始新任务（如训练→评估）时，切换本 Supervisor 监听的 run 目录。"""
        ptr = self._pointer_path()
        if ptr is None or not ptr.exists():
            return
        try:
            target = ptr.read_text(encoding="utf-8").strip()
        except Exception:
            return
        if not target:
            return
        new_dir = Path(target)
        if new_dir.resolve() == self.run_dir.resolve():
            return
        try:
            (new_dir / "state").mkdir(parents=True, exist_ok=True)
            self.run_dir = new_dir
            self.cfg = load_reset_config(new_dir)
            self.flag_path = new_dir / "state" / "resetFlag.txt"
            if not self.flag_path.exists():
                self.flag_path.write_text("1", encoding="utf-8")
            self.robot_pos_paths = [new_dir / "state" / "robot_pos.txt"]
            legacy = os.environ.get("COMPLETE_ROBOT_POS")
            if legacy:
                self.robot_pos_paths.append(Path(legacy))
            self.reset_index = 0
            self._seed_rng()
            _log("[supervisor] 已切换 run 目录 → {}".format(new_dir))
        except Exception as exc:  # noqa: BLE001
            _log("[supervisor] 切换 run 目录失败: {}".format(exc))

    def loop(self) -> None:
        _log("[supervisor] 等待 resetFlag=0 ...")
        while True:
            self._reload_run_dir_if_changed()
            try:
                flag = self.flag_path.read_text(encoding="utf-8").strip()
            except Exception:
                flag = "1"
            if flag == "0":
                try:
                    self.flag_path.write_text("1", encoding="utf-8")
                except Exception:
                    pass
                try:
                    self.robot.simulationResetPhysics()
                except Exception as exc:  # noqa: BLE001
                    print("[supervisor] simulationResetPhysics 失败: {}".format(exc))
                self.reset()
            self.robot.step(self.timestep)


def main() -> None:
    root = _resolve_root()
    if root not in os.sys.path:
        os.sys.path.insert(0, root)
    try:
        from .logs import set_root

        set_root(root)
    except Exception:
        pass
    _log("[supervisor] 启动（工程根 {}）".format(root))
    sup = ResetSupervisor()
    sup.loop()
