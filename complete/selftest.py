"""自检：在**不启动 Webots** 的前提下验证配置 / 种子 / 统计 / 结果四条链路。

用法::

    python -m complete selftest
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import List, Tuple

from . import config as config_mod
from . import registry, results as results_mod, seeds as seeds_mod, stats
from .config import PROJECT_ROOT
from .schema import Result


def _check(name: str, fn) -> Tuple[str, bool, str]:
    try:
        detail = fn()
        return (name, True, detail or "ok")
    except Exception as exc:  # noqa: BLE001
        return (name, False, "{}: {}".format(type(exc).__name__, exc))


def _config_files():
    """所有可运行的实验配置。

    排除 ``base.json``（公共默认值）—— 用"是否含 experiment 字段"来判定，
    避免以后再加 json 时漏排除。
    """
    out = []
    for p in sorted((PROJECT_ROOT / "configs").glob("*.json")):
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            out.append(p)  # 解析失败也交给 load_config 去报错
            continue
        if "experiment" in raw:
            out.append(p)
    return out


def _configs() -> str:
    files = _config_files()
    assert files, "configs/ 下没有实验配置"
    for f in files:
        cfg = config_mod.load_config(f)
        assert cfg["_hash"], "配置哈希为空"
        assert cfg["seeds"], "seeds 为空"
    return "{} 份配置全部可加载".format(len(files))


def _wilson() -> str:
    lo, hi = stats.wilson_ci(63, 100)
    assert 0.53 < lo < 0.55, lo
    assert 0.71 < hi < 0.73, hi
    lo2, hi2 = stats.wilson_ci(0, 10)
    assert lo2 == 0.0 and 0.2 < hi2 < 0.35, (lo2, hi2)
    return "wilson(63/100) = [{:.3f}, {:.3f}]".format(lo, hi)


def _mcnemar() -> str:
    p = stats.mcnemar_exact(10, 2)
    assert 0.0 < p < 0.05, p
    assert stats.mcnemar_exact(0, 0) == 1.0
    return "mcnemar(10,2) p={:.4f}".format(p)


def _seeds() -> str:
    tmp = Path(tempfile.mkdtemp(prefix="complete_seed_"))
    try:
        applied = seeds_mod.seed_everything(7)
        p = seeds_mod.write_seed_file(tmp, 7)
        assert p.exists()
        assert seeds_mod.read_seed_file(tmp) == 7
        seeds_mod.append_pose(tmp, {"i": 0, "x": 0.01, "y": 0.33, "z": -0.01})
        seeds_mod.append_pose(tmp, {"i": 1, "x": -0.05, "y": 0.33, "z": -0.02})
        poses = seeds_mod.load_poses(tmp)
        assert len(poses) == 2
        st = seeds_mod.pose_statistics(poses)
        assert st["count"] == 2
        return "写入/读回正常，框架={}".format(",".join(applied["frameworks"]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _result_roundtrip() -> str:
    tmp = Path(tempfile.mkdtemp(prefix="complete_res_"))
    try:
        run = tmp / "exp" / "test" / "seed0"
        results_mod.ensure_run_dirs(run)
        recs = [
            Result(method="main_hhppo", stage="catch", seed=0, episodes=100, successes=63),
            Result(method="main_hhppo", stage="catch", seed=1, episodes=100, successes=58),
            Result(method="single_hppo", stage="catch", seed=0, episodes=100, successes=49),
        ]
        for r in recs:
            results_mod.append_result(run, r)
        loaded = results_mod.load_results(run)
        assert len(loaded) == 3, len(loaded)
        rows = stats.aggregate([r.to_dict() for r in loaded])
        assert any(r["method"] == "main_hhppo" and r["runs"] == 2 for r in rows)
        table = stats.format_markdown_table(rows)
        assert "Wilson" in table
        return "{} 条记录，{} 行聚合".format(len(loaded), len(rows))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _schema_guard() -> str:
    ok = True
    try:
        Result(method="m", stage="catch", seed=0, episodes=10, successes=11)
        ok = False
    except Exception:
        pass
    assert ok, "successes>episodes 竟然通过了校验"
    try:
        Result(method="m", stage="unknown", seed=0, episodes=10, successes=1)
        raise AssertionError("未知阶段竟然通过了校验")
    except AssertionError:
        raise
    except Exception:
        pass
    return "越界计数与未知阶段均被拦截"


def _registry() -> str:
    names = registry.names()
    assert names, "注册表为空"
    checked = []
    for name in names:
        entry = registry.get(name)
        cfg = {"experiment": name, "method": entry["method"], "vendor": entry["vendor"],
               "mode": "test", "seeds": [0], "stages": entry["stages"],
               "episodes_per_stage": 100}
        adapter = registry.load_adapter(name, cfg)
        assert Path(adapter.vendor_root).exists(), adapter.vendor_root
        checked.append("{}@{}".format(name, adapter.vendor_root.name))
    return ", ".join(checked)


def _vendor_tree() -> str:
    vendor = PROJECT_ROOT / "vendor"
    assert vendor.exists(), "vendor/ 不存在"
    out = []
    for tag in ("main_hhppo", "single_hppo", "multi_ppo"):
        d = vendor / tag
        assert d.exists(), "缺少 " + str(d)
        py = len(list(d.rglob("*.py")))
        out.append("{}={}py".format(tag, py))
    return " ".join(out)


def _method_consistency() -> str:
    """每份配置的 method 必须与适配器自报名字一致，否则结果会被打错标签。"""
    files = _config_files()
    checked = []
    for f in files:
        cfg = config_mod.load_config(f)
        adapter = registry.load_adapter(cfg["experiment"], cfg)
        assert cfg["method"] == adapter.name, "{}: method={} 与 adapter.name={} 不一致".format(
            f.name, cfg["method"], adapter.name
        )
        checked.append(f.name)
    return "{} 份配置与适配器一致".format(len(checked))


def _selection() -> str:
    """实验选择：selection.py 里的值必须能在 registry 与 configs 里找到。"""
    from . import runtime

    sel = runtime.read_selection(PROJECT_ROOT)
    exp = sel.get("experiment")
    assert exp, "complete/selection.py 的 SELECTED_EXPERIMENT 为空"
    registry.get(exp)  # 未注册会抛 UnknownExperiment
    cfg_path = PROJECT_ROOT / "configs" / "exp_{}.json".format(exp)
    assert cfg_path.exists(), "缺少配置 {}".format(cfg_path.name)

    ctx = runtime.resolve(PROJECT_ROOT)
    assert ctx.cfg["experiment"] == exp
    assert "selection.py" in ctx.source or "COMPLETE_CONFIG" in ctx.source
    return "{}  seed={}".format(exp, sel.get("seed"))


CHECKS = [
    ("配置加载", _configs),
    ("方法名一致性", _method_consistency),
    ("实验选择", _selection),
    ("Wilson 区间", _wilson),
    ("McNemar 检验", _mcnemar),
    ("种子与位姿审计", _seeds),
    ("结果读写与聚合", _result_roundtrip),
    ("结果格式校验", _schema_guard),
    ("实验注册表", _registry),
    ("vendor 代码树", _vendor_tree),
]


def run(verbose: bool = True) -> int:
    failures = 0
    for name, fn in CHECKS:
        label, ok, detail = _check(name, fn)
        if verbose:
            mark = "PASS" if ok else "FAIL"
            print("[{}] {:<16} {}".format(mark, label, detail))
        if not ok:
            failures += 1
    if verbose:
        print("-" * 60)
        print("{} 项检查，{} 失败".format(len(CHECKS), failures))
    return 0 if failures == 0 else 1
