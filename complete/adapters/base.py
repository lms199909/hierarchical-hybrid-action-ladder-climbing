"""适配器基类：把三套异构工程收敛到同一个调用面。

三套代码的差异（这是整合的真正难点，不是目录结构）
--------------------------------------------------
* 主方法：``PPO_episoid_0(robot, ...)`` 由控制器传入 robot；路径在
  ``python_scripts.PPO.utils.Project_config``；
* 单智能体 / 多智能体：``PPO_episoid_1(model_path, ...)`` **自己**创建 Environment，
  路径在 ``python_scripts.Project_config``，且顶层 import 了 torch_geometric；
* 三套的批测函数名、参数名、输出 JSON 格式都不同。

因此适配器的职责只有三件事：
1. 把厂商代码放上 ``sys.path``，并把它写死的绝对路径**改写到本次 run 目录**；
2. 用"按签名过滤参数"的方式调用厂商函数，抵抗签名漂移；
3. 把厂商输出 JSON **转换**成统一 ``Result``。
"""
from __future__ import annotations

import inspect
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from .. import results as results_mod
from .. import seeds as seeds_mod
from ..config import PROJECT_ROOT, get
from ..schema import Result

VENDOR_ROOT = PROJECT_ROOT / "vendor"


class VendorMissing(RuntimeError):
    """vendor 目录不存在（多半是复制时漏了）。"""


class NotSupported(RuntimeError):
    """该阶段在这个方法里没有对应入口。"""


def _stage_from_filename(name: str) -> Optional[str]:
    low = name.lower()
    if "decision" in low:
        return "decision"
    if "upper" in low:
        return "upper"
    if "tai" in low:
        return "tai"
    if "catch" in low:
        return "catch"
    if "grasp" in low:  # single_hppo 里抓取叫 grasp
        return "catch"
    return None


class Adapter:
    """所有方法适配器的公共实现。"""

    name = "base"
    vendor_tag = ""
    project_config_module = "python_scripts.Project_config"
    supported_stages: List[str] = []

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.run_path = ""
        self.vendor_root = VENDOR_ROOT / (self.vendor_tag or cfg.get("vendor", ""))
        if not self.vendor_root.exists():
            raise VendorMissing(
                f"vendor 目录不存在: {self.vendor_root}\n"
                f"请确认已把三套工程复制到 vendor/{self.vendor_tag}/ 下。"
            )
        self._pc_module = None

    # ------------------------------------------------------------------ 环境
    def setup_python_path(self) -> None:
        """把 vendor 根目录放到 sys.path 首位，使 ``import python_scripts.*`` 生效。"""
        root = str(self.vendor_root)
        if root in sys.path:
            sys.path.remove(root)
        sys.path.insert(0, root)
        # 厂商代码里有 ``from controller import Robot`` 的模块，非 Webots 环境导入会失败，
        # 因此只在真正调用入口时才导入（见 _import_entry）。

    def project_config(self):
        """导入并缓存厂商的 ``Project_config`` 模块。"""
        if self._pc_module is None:
            self.setup_python_path()
            self._pc_module = __import__(self.project_config_module, fromlist=["path_list"])
        return self._pc_module

    def patch_paths(self, run_path: Path) -> Dict[str, str]:
        """把厂商 ``path_list`` 里的绝对路径改写到本次 run 目录。

        这样三套工程可以共存，也不会互相覆盖 checkpoint / 日志。

        **checkpoint 存在 mode 无关的共享目录**：``results/<exp>/checkpoints/seed<k>/``。
        否则 train 写到 ``train/seed0/ckpt``、test 去 ``test/seed0/ckpt`` 找，会永远找不到。
        """
        pc = self.project_config()
        path_list = getattr(pc, "path_list", None)
        if path_list is None:
            return {}

        ckpt_root = self.checkpoint_root(run_path)
        mapping: Dict[str, str] = {}
        for key in list(path_list.keys()):
            low = key.lower()
            new: Optional[Path] = None
            if "resetflag" in low:
                suffix = "resetFlag1.txt" if low.endswith("1") else "resetFlag.txt"
                new = run_path / "state" / suffix
            elif "model_path" in low or "checkpoint" in low:
                new = ckpt_root / key
            elif "log" in low:
                new = run_path / "logs" / key
            elif "photo" in low:
                new = run_path / "photo"
            elif "memory_graph" in low or "shu_ju" in low or "gps_path" in low:
                # [整合改动] 这几个键在厂商代码里是按“文件”打开的，不能建成目录
                suffix = ".pkl" if "memory_graph" in low else ".txt"
                new = ckpt_root / (key + suffix)
            if new is None:
                continue
            if str(new).endswith((".txt", ".pkl")):
                new.parent.mkdir(parents=True, exist_ok=True)
                if not new.exists():
                    # 只有 resetFlag 系列需要初值 "1"；其它 txt（gps/shu_ju）必须是空文件
                    initial = "1" if "resetflag" in new.name.lower() else ""
                    new.write_text(initial, encoding="utf-8")
            else:
                new.mkdir(parents=True, exist_ok=True)
            path_list[key] = str(new)
            mapping[key] = str(new)
        return mapping

    @staticmethod
    def checkpoint_root(run_path: Path) -> Path:
        """与 mode 无关的 checkpoint 根目录：``results/<exp>/checkpoints/seed<k>``。"""
        run_path = Path(run_path)
        try:
            return run_path.parents[1] / "checkpoints" / run_path.name
        except IndexError:
            return run_path / "ckpt"

    def prepare(self, run_path: Path, seed: int) -> Dict[str, Any]:
        """一次运行的开场：建目录、装种子、写种子文件、改写路径。"""
        run_path = Path(run_path)
        self.run_path = str(run_path)
        os.environ["COMPLETE_RUN_DIR"] = str(run_path)   # [整合改动] 供评估模块定位 run 目录
        dirs = results_mod.ensure_run_dirs(run_path)
        applied = seeds_mod.seed_everything(seed, deterministic=bool(get(self.cfg, "deterministic", True)))
        seeds_mod.write_seed_file(run_path, seed)
        results_mod.write_meta(run_path, self.cfg, seed)
        mapping = self.patch_paths(run_path)
        self._apply_train_limit()
        return {"seed": applied, "dirs": {k: str(v) for k, v in dirs.items()}, "paths": mapping}

    def _apply_train_limit(self) -> None:
        """把配置里的训练上限传给厂商代码（它们原本写死 10000 / 3000）。"""
        limit = get(self.cfg, "train.episodes")
        if limit:
            os.environ["COMPLETE_MAX_EPISODES"] = str(int(limit))
            print("[{}] 训练上限 COMPLETE_MAX_EPISODES={}".format(self.name, int(limit)))

    # ------------------------------------------------------------ 调用工具
    @staticmethod
    def call(fn: Callable, kwargs: Dict[str, Any]) -> Any:
        """按函数签名过滤 kwargs 后调用。

        三套代码的参数名不一致（``catch_dir`` / ``catch_model_dir`` / ``catch_model_path``），
        这里把所有别名都塞进 kwargs，让签名决定用哪个。这样即使厂商改了参数名，
        也不会因为 ``TypeError: unexpected keyword`` 直接崩掉。
        """
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return fn(**kwargs)
        params = sig.parameters
        accepts_kwargs = any(p.kind == p.VAR_KEYWORD for p in params.values())
        if accepts_kwargs:
            return fn(**kwargs)
        filtered = {k: v for k, v in kwargs.items() if k in params}
        return fn(**filtered)

    def _entry_module(self, module_path: str):
        self.setup_python_path()
        return __import__(module_path, fromlist=["_"])

    def call_entry(self, module_path: str, func_name: str, kwargs: Dict[str, Any]) -> Any:
        module = self._entry_module(module_path)
        fn = getattr(module, func_name, None)
        if fn is None:
            raise NotSupported(f"{module_path}.{func_name} 不存在（厂商代码可能改名了）")
        started = time.time()
        out = self.call(fn, kwargs)
        elapsed = time.time() - started
        print(f"[{self.name}] {module_path}.{func_name} 完成，用时 {elapsed/60:.1f} min")
        return out

    # ------------------------------------------------------------ 训练/评估
    def train(self, robot=None) -> None:
        raise NotImplementedError

    def evaluate(self, robot=None) -> None:
        # [整合改动] 动作空间三态对照：per_servo（默认）/ global / none
        try:
            from ..gate_modes import install as _install_gate_mode
            mode = str(get(self.cfg, "eval.gate_mode", "per_servo") or "per_servo")
            _install_gate_mode(mode)
            if bool(get(self.cfg, "eval.action_log", False)):
                from ..action_log import install as _install_action_log
                _install_action_log()
        except Exception as _exc:  # noqa: BLE001
            print("[gate_modes] 安装失败（忽略）:", _exc)
        """逐个阶段调用厂商批测入口；没有入口的阶段记为 skipped，不算失败。"""
        stage_kwargs = self._stage_kwargs()
        tol = get(self.cfg, "eval.success_distance", {}) or {}
        errors = []
        skipped = []
        for stage in self._stages_in_cfg():
            if stage not in self.supported_stages:
                skipped.append(f"{stage}: 该方法无此阶段")
                continue
            entry = self.EVAL_ENTRIES.get(stage)  # type: ignore[attr-defined]
            if entry is None:
                skipped.append(f"{stage}: 未提供评估入口")
                continue
            module_path, func_name = entry
            try:
                call_kwargs = dict(stage_kwargs, robot=robot)
                # 阈值按阶段取：catch 0.04 / tai 0.03 / upper 0.04
                call_kwargs["success_distance_threshold"] = float(tol.get(stage, 0.04))
                # 上层抓取没有 episodes 参数，用 max_cycles 承接 E1 的回合数
                if stage == "upper":
                    call_kwargs["max_cycles"] = int(get(self.cfg, "episodes_per_stage", 100))
                    # [整合改动] 上抓批测不要写到整链结果文件，改写到 test_log/upper_ground_success_rates.json
                    # threshold sensitivity 用独立文件名，避免不同阈值互相覆盖
                    upper_threshold = float(tol.get("upper", 0.04))
                    if abs(upper_threshold - 0.04) > 1e-9:
                        result_name = "upper_ground_success_rates_thr%03d.json" % int(round(upper_threshold * 1000))
                    else:
                        result_name = "upper_ground_success_rates.json"
                    call_kwargs["result_file"] = str(Path(self.run_path) / "test_log" / result_name)
                self.call_entry(module_path, func_name, call_kwargs)
            except Exception as exc:  # noqa: BLE001 - 单个阶段失败不应中断其它阶段
                errors.append(f"{stage}: {type(exc).__name__}: {exc}")
        if skipped:
            print("[{}] 跳过: {}".format(self.name, "; ".join(skipped)))
        if errors:
            missing = all("FileNotFoundError" in e for e in errors)
            msg = "以下阶段评估失败:\n  " + "\n  ".join(errors)
            if missing:
                msg += (
                    "\n\n这是 test 模式找不到模型，不是崩溃。两条路："
                    "\n  1) 先训练：把配置里的 \"mode\" 改成 \"train\""
                    "\n     （或在 complete/selection.py 的 OVERRIDES 里写 {{\"mode\": \"train\"}}），"
                    "\n     训练产物会存到 {}，之后把 mode 改回 test 即可直接评估；".format(
                        self.checkpoint_root(Path(self.run_path)) if self.run_path else "<results>/<exp>/checkpoints/seed<k>")
                    + "\n  2) 如果你已有 checkpoint，把它放进上面的目录（子目录名同 path_list 的 key，"
                    "\n     例如 catch/、tai/、upper/、decision/）。"
                )
            raise RuntimeError(msg)

    def _stages_in_cfg(self) -> List[str]:
        return [s for s in (self.cfg.get("stages") or []) if s != "full_climb" or s in self.supported_stages]

    def _prepare_best_only_dir(self, run_path: Path, stage: str, episode: int) -> Optional[str]:
        """E13/E11 用：把指定回合的 checkpoint 单独放进一个目录，只评估这一个模型。"""
        path_list = getattr(self.project_config(), "path_list", {}) or {}
        src = Path(pick_checkpoint_dir(path_list, self.checkpoint_root(run_path), stage))
        if not src.is_dir():
            return None
        target = None
        for f in sorted(src.glob("*.ckpt")):
            parts = "".join(ch if ch.isdigit() else " " for ch in f.stem).split()
            if parts and int(parts[-1]) == int(episode):
                target = f
                break
        if target is None:
            print("[only_best] {}: 未找到第 {} 回合的 checkpoint，改用全部模型".format(stage, episode))
            return None
        out_dir = Path(run_path) / "best_only" / stage
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("*.ckpt"):
            old.unlink()
        dst = out_dir / target.name
        with open(target, "rb") as fi, open(dst, "wb") as fo:
            fo.write(fi.read())
        print("[only_best] {}: 只评估 {}".format(stage, target.name))
        return str(out_dir)

    def _stage_kwargs(self) -> Dict[str, Any]:
        """给厂商函数准备一份"尽力而为"的参数表（会被签名过滤）。"""
        run_path = Path(self.run_path)
        ckpt = self.checkpoint_root(run_path)
        path_list = getattr(self.project_config(), "path_list", {}) or {}
        episodes = int(get(self.cfg, "episodes_per_stage", 100))
        tol = get(self.cfg, "eval.success_distance", {}) or {}
        climb = get(self.cfg, "eval.full_climb", {}) or {}

        only_best = get(self.cfg, "eval.only_best", {}) or {}

        def _dir(*names: str) -> str:
            stage = names[0]
            if isinstance(only_best, dict) and str(stage) in only_best:
                picked = self._prepare_best_only_dir(run_path, stage, int(only_best[str(stage)]))
                if picked:
                    return picked
            return pick_checkpoint_dir(path_list, ckpt, *names)

        def _latest(dir_path: str) -> str:
            """目录里回合编号最大的 ``.ckpt``；找不到就原样返回目录。

            厂商的 ``*_model_path`` 参数要的是**单个文件**（它们只做 os.path.exists 检查，
            传目录能通过检查但 torch.load 会失败），所以这里必须取到具体文件。
            """
            d = Path(dir_path)
            files = list(d.glob("*.ckpt")) if d.is_dir() else []
            if not files:
                return str(dir_path)

            def _num(p: Path) -> int:
                parts = "".join(ch if ch.isdigit() else " " for ch in p.stem).split()
                return int(parts[-1]) if parts else -1

            return str(max(files, key=_num))

        # [整合改动] E8：评估侧同样按配置切换图像分支
        if bool(get(self.cfg, "eval.no_image", False)):
            os.environ["COMPLETE_NO_IMAGE"] = "1"
        else:
            os.environ.pop("COMPLETE_NO_IMAGE", None)
        rule_mode = bool(get(self.cfg, "eval.rule_decision", False))
        no_mirror = bool(get(self.cfg, "eval.no_mirror", False))
        no_gate = bool(get(self.cfg, "eval.no_gate", False))

        return {
            "episodes": episodes,
            "max_steps_per_episode": int(get(self.cfg, "max_steps_per_episode", 20)),
            "success_distance_threshold": float(tol.get("catch", 0.04)),
            "catch_distance_threshold": float(tol.get("catch", 0.04)),
            "max_cycles": int(climb.get("cycles", 100)),
            "max_stairs_per_cycle": int(climb.get("max_rungs", 8)),
            "decision_dir": _dir("decision"),
            "catch_dir": _dir("catch"),
            "tai_dir": _dir("tai"),
            "upper_dir": _dir("upper"),
            "decision_model_dir": _dir("decision"),
            "catch_model_dir": _dir("catch"),
            "tai_model_dir": _dir("tai"),
            "upper_model_dir": _dir("upper"),
            "catch_model_path": _latest(_dir("catch")),
            "tai_model_path": _latest(_dir("tai")),
            "upper_model_path": _latest(_dir("upper")),
            "decision_model_path": _latest(_dir("decision")),
            "rule_decision": rule_mode,
            "no_mirror": no_mirror,
            "no_gate": no_gate,
            "result_file": str(run_path / "logs" / (
                "full_climb_rule_result.json" if rule_mode
                else ("full_climb_nogate_result.json" if no_gate
                      else ("full_climb_nomirror_result.json" if no_mirror
                            else (("full_climb_gate%s_result.json" % str(get(self.cfg, "eval.gate_mode", "per_servo")))
                        if str(get(self.cfg, "eval.gate_mode", "per_servo")) not in ("", "per_servo")
                        else ("full_climb_noimage_result.json" if bool(get(self.cfg, "eval.no_image", False))
                                  else "full_climb_test_result.json")))))),
            "tai_checkpoint_dir": _dir("tai"),
            "upper_checkpoint_dir": _dir("upper"),
            "catch_checkpoint_dir": _dir("catch"),
        }

    # ------------------------------------------------------------ 结果收集
    def collect(self, run_path: Path) -> List[Result]:
        """扫描 run 目录下厂商写出的 JSON，转成统一 ``Result``。"""
        run_path = Path(run_path)
        out: List[Result] = []
        episodes_cfg = int(get(self.cfg, "episodes_per_stage", 100))

        for path in sorted(run_path.rglob("*success_rates*.json")):
            stage = _stage_from_filename(path.name)
            if stage is None:
                continue
            out.extend(self._parse_rate_file(path, stage, episodes_cfg))

        climb_file = run_path / "logs" / "full_climb_test_result.json"
        if climb_file.exists():
            out.extend(self._parse_climb_file(climb_file))

        return out

    def _parse_rate_file(self, path: Path, stage: str, default_episodes: int) -> List[Result]:
        """兼容两种厂商格式：

        A. ``{"episode_num": [...], "success_rate": [...]}``（同一文件多个 checkpoint）
        B. ``[{"model_path": ..., "episodes": 100, "success_rate": 0.63}, ...]``
        """
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = []

        if isinstance(raw, dict):
            rates = raw.get("success_rate") or []
            nums = raw.get("episode_num") or list(range(len(rates)))
            for idx, rate in enumerate(rates):
                items.append(
                    {
                        "model": str(nums[idx]) if idx < len(nums) else str(idx),
                        "episodes": None,
                        "success_rate": float(rate),
                    }
                )
        elif isinstance(raw, list):
            for entry in raw:
                if not isinstance(entry, dict) or "success_rate" not in entry:
                    continue
                items.append(
                    {
                        "model": entry.get("model_path", ""),
                        "episodes": entry.get("episodes"),
                        "success_rate": float(entry["success_rate"]),
                    }
                )

        out = []
        for item in items:
            eps = item["episodes"] or default_episodes
            rate = max(0.0, min(1.0, item["success_rate"]))
            successes = int(round(rate * eps))
            out.append(
                Result(
                    method=self.name,
                    stage=stage,
                    seed=int(get(self.cfg, "seed", 0)),
                    episodes=int(eps),
                    successes=successes,
                    success_rate=rate,
                    config_hash=str(self.cfg.get("_hash", "")),
                    model_path=str(item["model"]),
                    extra={
                        "source_file": _safe_rel(path),
                        "assumed_episodes": item["episodes"] is None,
                    },
                )
            )
        return out

    def _parse_climb_file(self, path: Path) -> List[Result]:
        raw = json.loads(path.read_text(encoding="utf-8"))
        cycles = raw.get("cycles") if isinstance(raw, dict) else raw
        if not isinstance(cycles, list) or not cycles:
            return []
        successes = sum(1 for c in cycles if c.get("success"))
        rungs = [int(c.get("rungs", 0)) for c in cycles]
        return [
            Result(
                method=self.name,
                stage="full_climb",
                seed=int(get(self.cfg, "seed", 0)),
                episodes=len(cycles),
                successes=successes,
                config_hash=str(self.cfg.get("_hash", "")),
                extra={
                    "max_rungs": max(rungs) if rungs else 0,
                    "mean_rungs": sum(rungs) / len(rungs) if rungs else 0.0,
                    "failures": _count_failures(cycles),
                    "source_file": path.name,
                },
            )
        ]


def _count_failures(cycles: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    dist: Dict[str, int] = {}
    for c in cycles:
        if not c.get("success"):
            stage = c.get("failed_stage") or "unknown"
            dist[stage] = dist.get(stage, 0) + 1
    return dist


def pick_checkpoint_dir(path_list: Dict[str, Any], ckpt_root: Path, *names: str) -> str:
    """按阶段名从厂商 ``path_list`` 里挑出 checkpoint 目录。

    训练侧写的是 ``path_list['model_path_catch_PPO_h']``，评估侧必须读同一处，
    否则"训练→评估"会各自指向不同目录（这是之前 test 模式找不到模型的直接原因）。

    优先级：含 ``ppo_h`` 的键 > 含 ``ppo`` 的键 > 其它；同档取名字最短的。
    """
    lowered = [(k, str(k).lower()) for k in (path_list or {})]
    cands = [k for k, low in lowered if "model_path" in low and any(n in low for n in names)]
    if cands:
        def _rank(key):
            low = key.lower()
            tier = 0 if "ppo_h" in low else (1 if "ppo" in low else 2)
            return (tier, len(key))

        cands.sort(key=_rank)
        return str(path_list[cands[0]])
    return str(Path(ckpt_root) / names[0])


def _safe_rel(path: Path) -> str:
    """尽量给出短路径，失败就退回文件名。"""
    try:
        return path.name if len(path.parts) < 4 else "/".join(path.parts[-3:])
    except Exception:  # pragma: no cover
        return str(path.name)


def set_run_path(adapter: Adapter, run_path: Path) -> None:
    """把 run 目录挂到适配器上（供 ``_stage_kwargs`` 使用）。"""
    adapter.run_path = str(run_path)  # type: ignore[attr-defined]
