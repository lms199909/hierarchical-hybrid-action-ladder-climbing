"""命令行入口：``python -m complete <command>``。

命令
----
list     列出已注册实验
plan     解析配置、检查 vendor/入口是否存在、给出每个种子的 run 目录与启动方式
run      生成 Webots 启动脚本（本命令不直接拉起仿真，因为仿真必须在 Webots 里跑）
stats    汇总 results/ 下的结果，输出 Markdown 表与 CSV
selftest 自检（配置 / 种子 / 统计 / 结果读写）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config as config_mod
from . import registry, results as results_mod, runtime, seeds as seeds_mod, stats
from .config import PROJECT_ROOT, get
from .schema import Result


def _print(msg: str = "") -> None:
    print(msg)


# --------------------------------------------------------------------- menu
def cmd_menu(args: argparse.Namespace) -> int:
    """保留兼容：menu 命令已废弃，等价于查看/设置 selection。"""
    _print("菜单已移除：实验选择改为直接改 complete/selection.py。")
    sel = runtime.read_selection(PROJECT_ROOT)
    _print("当前选择: experiment={}  seed={}".format(sel.get("experiment"), sel.get("seed")))
    _print("用法: python -m complete use --experiment main_hhppo --seed 0")
    return 0


# ------------------------------------------------------------------- doctor
def cmd_doctor(args: argparse.Namespace) -> int:
    """模型保存自检：确认 checkpoint 目录可写、torch 能存取。"""
    from . import checkpoint_guard, runtime

    try:
        ctx = runtime.resolve(PROJECT_ROOT)
    except Exception as exc:  # noqa: BLE001
        _print("[错误] 无法解析实验: {}".format(exc))
        return 2

    _print("实验: {}  mode={}  seed={}".format(ctx.cfg["experiment"], ctx.cfg["mode"], ctx.seed))
    _print("run_dir: {}".format(ctx.run_dir))

    try:
        adapter = registry.load_adapter(ctx.cfg["experiment"], ctx.cfg)
        adapter.patch_paths(ctx.run_dir)          # 建出与训练一致的四个子目录
        ckpt_root = adapter.checkpoint_root(ctx.run_dir)
    except Exception as exc:  # noqa: BLE001
        _print("[警告] 无法加载厂商配置（{}），退化为只检查根目录".format(exc))
        ckpt_root = results_mod.results_root(ctx.cfg) / str(ctx.cfg["experiment"]) / "checkpoints" / "seed{}".format(ctx.seed)

    report = checkpoint_guard.run(PROJECT_ROOT, ckpt_root, out_log=_print)
    _print()
    _print("报告已写入: logs/checkpoint_selfcheck.json")
    return 0 if report["ok"] else 1


# --------------------------------------------------------------------- list
def cmd_list(args: argparse.Namespace) -> int:
    _print("已注册实验：")
    _print(registry.describe_table())
    _print()
    _print("可用配置：")
    for p in sorted((PROJECT_ROOT / "configs").glob("exp_*.json")):
        _print("  configs/{}".format(p.name))

    sel = runtime.read_selection(PROJECT_ROOT)
    _print()
    _print("当前选择（complete/selection.py）: experiment={}  seed={}".format(
        sel.get("experiment"), sel.get("seed")))
    _print("切换方式：改 complete/selection.py，或 python -m complete use --experiment <名字> --seed <n>")
    return 0


# --------------------------------------------------------------------- plan
def _module_file(adapter, module_path: str) -> Path:
    rel = module_path.replace(".", "/") + ".py"
    return adapter.vendor_root / rel


def _check_entries(adapter) -> List[str]:
    problems = []
    entries = []
    train = getattr(adapter, "TRAIN_ENTRY", None)
    if train:
        entries.append(train)
    entries.extend((getattr(adapter, "EVAL_ENTRIES", {}) or {}).values())
    for module_path, func_name in entries:
        f = _module_file(adapter, module_path)
        if not f.exists():
            problems.append("缺少入口文件: {}（{}）".format(f, func_name))
    return problems


def cmd_plan(args: argparse.Namespace) -> int:
    cfg = config_mod.load_config(args.config, overrides=_cli_overrides(args))
    _print("=" * 68)
    _print(config_mod.describe(cfg))
    _print("=" * 68)

    try:
        adapter = registry.load_adapter(cfg["experiment"], cfg)
    except Exception as exc:  # noqa: BLE001
        _print("[错误] 无法实例化适配器: {}: {}".format(type(exc).__name__, exc))
        return 2

    problems = _check_entries(adapter)
    _print("vendor 目录 : {}".format(adapter.vendor_root))
    _print("支持阶段    : {}".format(", ".join(adapter.supported_stages)))
    if problems:
        _print("入口检查    : 有 {} 个问题".format(len(problems)))
        for p in problems:
            _print("  - " + p)
    else:
        _print("入口检查    : 通过")

    _print()
    for seed in cfg["seeds"]:
        rd = results_mod.run_dir(cfg, seed)
        _print("seed={:<3} run_dir = {}".format(seed, rd))
    _print()
    _print("在 Webots 中启动控制器前，请设置以下环境变量（run 命令会自动生成脚本）：")
    for key, value in _env_vars(cfg, cfg["seeds"][0]).items():
        _print("  set {}={}".format(key, value))
    return 0


def _env_vars(cfg: Dict[str, Any], seed: int) -> Dict[str, str]:
    return {
        "COMPLETE_ROOT": str(PROJECT_ROOT),
        "COMPLETE_CONFIG": str(PROJECT_ROOT / cfg["_source"]),
        "COMPLETE_METHOD": str(cfg["method"]),
        "COMPLETE_SEED": str(seed),
        "COMPLETE_RUN_DIR": str(results_mod.run_dir(cfg, seed)),
    }


def _cli_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    over: Dict[str, Any] = {}
    if getattr(args, "mode", None):
        over["mode"] = args.mode
    if getattr(args, "seeds", None):
        over["seeds"] = [int(s) for s in args.seeds]
    if getattr(args, "stages", None):
        over["stages"] = [s.strip() for s in args.stages if s.strip()]
    if getattr(args, "episodes", None):
        over["episodes_per_stage"] = int(args.episodes)
    return over


# ---------------------------------------------------------------------- use
def cmd_use(args: argparse.Namespace) -> int:
    """把选择写进 ``complete/selection.py``（等价于你手动改那两行常量）。"""
    experiment = None
    if getattr(args, "experiment", None):
        experiment = args.experiment
    elif getattr(args, "config", None):
        experiment = Path(args.config).stem
        if experiment.startswith("exp_"):
            experiment = experiment[4:]
    if not experiment:
        _print("[错误] 需要 --experiment 或 --config")
        return 2

    cfg_path = PROJECT_ROOT / "configs" / "exp_{}.json".format(experiment)
    if not cfg_path.exists():
        available = ", ".join(sorted(p.stem[4:] for p in (PROJECT_ROOT / "configs").glob("exp_*.json")))
        _print("[错误] 没有这个实验: {}\n可选: {}".format(experiment, available))
        return 2

    cfg = config_mod.load_config(cfg_path)
    seed = args.seed if args.seed is not None else cfg["seeds"][0]
    out = runtime.write_selection(experiment, seed, root=PROJECT_ROOT, mode=getattr(args, "mode", None))

    _print("已选择实验: {}  (method={}, mode={}, seed={})".format(
        cfg["experiment"], cfg["method"], getattr(args, "mode", None) or cfg["mode"], seed))
    _print("写入: {}".format(out))
    _print()
    _print("重新运行 Webots 的仿真即可生效（Reload World 或重新 Play）。")
    return 0


# ---------------------------------------------------------------------- run
LAUNCH_TEMPLATE = """# 由 `python -m complete run` 生成，可直接在 PowerShell 里执行
$env:COMPLETE_ROOT = "{root}"
$env:COMPLETE_CONFIG = "{config}"
$env:COMPLETE_METHOD = "{method}"
$env:COMPLETE_SEED = "{seed}"
$env:COMPLETE_RUN_DIR = "{run_dir}"

# Webots 可执行文件路径请按本机情况修改
$Webots = "C:\\Program Files\\Webots\\msys64\\mingw64\\bin\\webots.exe"
$World  = "{world}"

& $Webots --mode=fast $World
"""


def _resolve_world(cfg: Dict[str, Any], adapter) -> Path:
    """世界文件优先取工程根下的 ``worlds/``，没有再去 vendor 里找。"""
    rel = cfg.get("world", "worlds/jiu_jia_zhua3.wbt")
    candidates = [PROJECT_ROOT / rel, PROJECT_ROOT / "vendor" / adapter.vendor_tag / rel]
    for cand in candidates:
        if cand.exists():
            return cand.resolve()
    return candidates[0].resolve()


def cmd_run(args: argparse.Namespace) -> int:
    cfg = config_mod.load_config(args.config, overrides=_cli_overrides(args))
    adapter = registry.load_adapter(cfg["experiment"], cfg)
    world_path = _resolve_world(cfg, adapter)

    made = []
    for seed in cfg["seeds"]:
        rd = results_mod.run_dir(cfg, seed)
        rd.mkdir(parents=True, exist_ok=True)
        results_mod.ensure_run_dirs(rd)
        seeds_mod.write_seed_file(rd, seed)
        results_mod.write_meta(rd, cfg, seed)
        env = _env_vars(cfg, seed)
        script = LAUNCH_TEMPLATE.format(
            root=env["COMPLETE_ROOT"],
            config=env["COMPLETE_CONFIG"],
            method=env["COMPLETE_METHOD"],
            seed=env["COMPLETE_SEED"],
            run_dir=env["COMPLETE_RUN_DIR"],
            world=str(world_path),
        )
        out = rd / "launch.ps1"
        out.write_text(script, encoding="utf-8")
        made.append(out)

    _print("已生成 {} 个启动脚本：".format(len(made)))
    for p in made:
        _print("  " + str(p))
    _print()
    _print("接下来：")
    _print("  1) 用 Webots 打开 {}；".format(world_path))
    _print("  2) 执行对应 launch.ps1（脚本里用 COMPLETE_CONFIG / COMPLETE_SEED 指定本次运行）；")
    _print("  3) 跑完后执行 `python -m complete stats`。")
    _print()
    _print("若想在 Webots 里直接点运行（不经过 launch.ps1），")
    _print("请先 `python -m complete use --experiment <名字> --seed <n>` 或直接改 complete/selection.py。")
    return 0


# -------------------------------------------------------------------- stats
def cmd_stats(args: argparse.Namespace) -> int:
    root = Path(args.results) if args.results else results_mod.results_root()
    try:
        records = results_mod.load_results(root)
    except FileNotFoundError as exc:
        _print("[错误] " + str(exc))
        return 2

    if not records:
        _print("在 {} 下没有找到 results.jsonl".format(root))
        return 1

    bad = [r for r in records if not r.is_consistent()]
    if bad:
        _print("[警告] {} 条记录的 rate 与 successes/episodes 不一致，已按计数重算".format(len(bad)))
        for r in bad:
            r.success_rate = r.successes / r.episodes

    rows = stats.aggregate([r.to_dict() for r in records])
    table = stats.format_markdown_table(rows)

    out_dir = Path(args.out) if args.out else (PROJECT_ROOT / "tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "main_table.md").write_text(table + "\n", encoding="utf-8")

    header = "method,stage,runs,seeds,episodes_total,successes_total,mean,std,ci_low,ci_high,pooled"
    lines = [header]
    for r in rows:
        lines.append(
            "{method},{stage},{runs},{seeds},{episodes_total},{successes_total},{mean:.6f},{std:.6f},{ci_low:.6f},{ci_high:.6f},{pooled:.6f}".format(
                method=r["method"], stage=r["stage"], runs=r["runs"],
                seeds="|".join(str(s) for s in r["seeds"]),
                episodes_total=r["episodes_total"], successes_total=r["successes_total"],
                mean=r["mean"], std=r["std"], ci_low=r["ci_low"], ci_high=r["ci_high"],
                pooled=r["pooled"],
            )
        )
    (out_dir / "main_table.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    _print(table)
    _print()
    _print("已写入: {}, {}".format(out_dir / "main_table.md", out_dir / "main_table.csv"))
    return 0


# ----------------------------------------------------------------- selftest
def cmd_selftest(args: argparse.Namespace) -> int:
    from . import selftest

    return selftest.run(verbose=True)


# --------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="complete", description="爬梯工程统一入口")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("list", help="列出已注册实验").set_defaults(func=cmd_list)

    p_use = sub.add_parser("use", help="选择实验（改 complete/selection.py）")
    p_use.add_argument("--experiment", default=None,
                       help="main_hhppo / single_hppo / multi_ppo")
    p_use.add_argument("--config", default=None, help="也可以直接给 configs/exp_*.json")
    p_use.add_argument("--seed", type=int, default=None)
    p_use.add_argument("--mode", choices=["train", "test"], default=None,
                       help="训练还是评估；会写进 OVERRIDES")
    p_use.set_defaults(func=cmd_use)

    p_menu = sub.add_parser("menu", help="（已废弃）查看当前选择")
    p_menu.set_defaults(func=cmd_menu)

    p_plan = sub.add_parser("plan", help="解析配置并检查入口")
    p_plan.add_argument("--config", required=True)
    p_plan.add_argument("--mode", choices=["train", "test"])
    p_plan.add_argument("--seeds", nargs="+")
    p_plan.add_argument("--stages", nargs="+")
    p_plan.add_argument("--episodes", type=int)
    p_plan.set_defaults(func=cmd_plan)

    p_run = sub.add_parser("run", help="生成 Webots 启动脚本")
    p_run.add_argument("--config", required=True)
    p_run.add_argument("--mode", choices=["train", "test"])
    p_run.add_argument("--seeds", nargs="+")
    p_run.add_argument("--stages", nargs="+")
    p_run.add_argument("--episodes", type=int)
    p_run.set_defaults(func=cmd_run)

    p_stats = sub.add_parser("stats", help="汇总结果")
    p_stats.add_argument("--results", default=None)
    p_stats.add_argument("--out", default=None)
    p_stats.set_defaults(func=cmd_stats)

    sub.add_parser("doctor", help="模型保存自检（目录/权限/torch 存取）").set_defaults(func=cmd_doctor)

    sub.add_parser("selftest", help="自检").set_defaults(func=cmd_selftest)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 1
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
