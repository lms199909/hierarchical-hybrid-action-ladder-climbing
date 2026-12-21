"""Webots 控制器统一入口。

支持单任务与“套件”两种模式：
* 单任务：读 complete/selection.py 的 SELECTED_EXPERIMENT / SELECTED_SEED；
* 套件：若 complete/selection.py 定义了 SUITE（[(配置名, 种子), ...]），
  则按顺序在同一控制器进程内依次执行每个任务（训练/评估自动衔接）。
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path


def _project_root() -> str:
    env = os.environ.get("COMPLETE_ROOT")
    if env and os.path.isdir(env):
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, "..", ".."))


ROOT = _project_root()
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    from complete.logs import log, set_root

    set_root(ROOT)
    log("[complete_controller] 启动（工程根 {}）".format(ROOT))
except Exception as exc:  # noqa: BLE001
    print("[complete_controller] 启动，但日志模块不可用: {}".format(exc), flush=True)
    log = print  # type: ignore


def _suite_jobs():
    """读取 selection.SUITE；返回 [(配置名, 种子), ...] 或 None。"""
    try:
        from complete import selection as sel_mod
    except Exception:  # noqa: BLE001
        return None
    suite = getattr(sel_mod, "SUITE", None)
    if not suite:
        return None
    jobs = []
    for item in suite:
        if isinstance(item, (list, tuple)):
            name = str(item[0])
            seed = int(item[1]) if len(item) > 1 and item[1] is not None else None
            jobs.append((name, seed))
        else:
            jobs.append((str(item), None))
    return jobs


def _write_status(status, finished=False):
    try:
        p = Path(ROOT) / "results" / "_suite_status.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"finished": finished, "jobs": status, "ts": time.time()},
                                ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def _run_one(robot, ctx, tag, registry):
    """执行单个任务（train 或 test），返回退出码。"""
    from complete import results as results_mod
    from complete.logs import banner

    cfg = ctx.cfg
    seed = ctx.seed
    run_path = ctx.run_dir

    banner("[complete_controller] 开始运行  {}".format(tag))
    log("  配置来源   : {}".format(ctx.source))
    log("  配置文件   : {}".format(ctx.cfg_path))
    log("  experiment : {}".format(cfg["experiment"]))
    log("  mode       : {}".format(cfg["mode"]))
    log("  seed       : {}".format(seed))
    log("  run_dir    : {}".format(run_path))

    # [套件修复] 尽早发布 run 目录指针，避免 Supervisor 读到上一任务的旧指针
    try:
        _ptr = Path(ROOT) / "results" / "_active_run_dir.txt"
        _ptr.parent.mkdir(parents=True, exist_ok=True)
        _ptr.write_text(str(run_path), encoding="utf-8")
    except Exception:
        pass
    try:
        adapter = registry.load_adapter(cfg["experiment"], cfg)
        info = adapter.prepare(run_path, seed)
        log("[complete_controller] 种子已设置: {}".format(info["seed"]))
        # [套件修复] 告诉 Supervisor 当前任务的 run 目录（供其动态切换 resetFlag 监听路径）
        try:
            _ptr = Path(ROOT) / "results" / "_active_run_dir.txt"
            _ptr.parent.mkdir(parents=True, exist_ok=True)
            _ptr.write_text(str(run_path), encoding="utf-8")
        except Exception:
            pass

        if cfg["mode"] == "train" and not os.environ.get("COMPLETE_SKIP_SAVE_CHECK"):
            from complete import checkpoint_guard

            try:
                checkpoint_guard.ensure_or_raise(ROOT, adapter.checkpoint_root(run_path), out_log=log)
            except checkpoint_guard.CheckpointSelfCheckError as exc:
                banner("[complete_controller] 中止：模型保存自检未通过")
                for line in str(exc).splitlines():
                    log("  " + line)
                return 4

        if cfg["mode"] == "train":
            adapter.train(robot)
        else:
            adapter.evaluate(robot)
    except ModuleNotFoundError as exc:
        banner("[complete_controller] 缺少依赖：{}".format(exc))
        return 3
    except Exception:  # noqa: BLE001
        log("[complete_controller] 运行中抛出异常：")
        for line in traceback.format_exc().splitlines():
            log("  " + line)
        return 1

    records = adapter.collect(run_path)
    for rec in records:
        results_mod.append_result(run_path, rec)
    if records:
        results_mod.write_summary(run_path, records)
        log("[complete_controller] 收集到 {} 条结果 -> {}".format(len(records), run_path / "results.jsonl"))
    else:
        log("[complete_controller] 未收集到结果")
    return 0


def main() -> int:
    from complete import registry
    from complete.logs import banner, log as _log
    from complete.runtime import RuntimeConfigError, resolve

    robot = None
    try:
        from controller import Robot

        robot = Robot()
        _log("[complete_controller] Robot() 已创建")
    except Exception as exc:  # noqa: BLE001
        _log("[complete_controller] 未检测到 Webots 运行时（{}），进入离线校验模式".format(exc))

    jobs = _suite_jobs()

    if not jobs:
        try:
            ctx = resolve(ROOT)
        except RuntimeConfigError as exc:
            banner("[complete_controller] 未就绪：\n{}".format(exc))
            return 2
        rc = _run_one(robot, ctx, "single", registry)
        _finish(ctx.cfg, robot)
        return rc

    _log("[complete_controller] 套件模式，共 {} 个任务".format(len(jobs)))
    status = []
    rc_all = 0
    for i, (name, seed) in enumerate(jobs, 1):
        # 每个任务开始前清掉上一任务残留的环境变量，避免 run_dir / 训练预算串台
        for _k in ("COMPLETE_RUN_DIR", "COMPLETE_MAX_EPISODES", "COMPLETE_TEST_EPISODES",
                   "COMPLETE_NO_IMAGE", "COMPLETE_GATE_MODE", "COMPLETE_REWARD_MULT",
                   "COMPLETE_CONFIG", "COMPLETE_SEED"):
            os.environ.pop(_k, None)
        try:
            from complete import runtime as _rt

            ctx = _rt.resolve(ROOT, seed_override=seed, config_path="configs/exp_{}.json".format(name))
        except RuntimeConfigError as exc:
            banner("[complete_controller] 任务 {}/{} 未就绪：\n{}".format(i, len(jobs), exc))
            status.append({"job": name, "seed": seed, "rc": 2})
            rc_all = 2
            _write_status(status)
            continue
        tag = "job {}/{} ({}, seed {})".format(i, len(jobs), name, seed)
        rc = _run_one(robot, ctx, tag, registry)
        status.append({"job": name, "seed": seed, "rc": rc})
        _write_status(status)
        if rc != 0:
            rc_all = rc
            _log("[complete_controller] 任务 {} 返回 {}，继续下一个".format(tag, rc))
        try:
            if robot is not None:
                for _ in range(5):
                    robot.step(int(robot.getBasicTimeStep()))
        except Exception:  # noqa: BLE001
            pass
    _write_status(status, finished=True)
    _finish({}, robot)
    return rc_all


def _finish(cfg, robot) -> None:
    from complete.logs import banner, log

    hold = bool((cfg or {}).get("hold_after_finish", False))
    banner("[complete_controller] 本次运行结束（训练/评估预算已用完）")
    if not hold or robot is None:
        log("  → 控制器进程即将退出，仿真中的机器人将不再受控（这不是崩溃）")
        return
    log("  → hold_after_finish = true：控制器保持在线，仿真继续运行")
    try:
        ts = int(robot.getBasicTimeStep())
        while robot.step(ts) != -1:
            pass
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        from complete.logs import log as _l

        _l("[complete_controller] 未捕获异常退出：")
        for line in traceback.format_exc().splitlines():
            _l("  " + line)
        raise
