import sys
import os
import json
import importlib
import traceback
from datetime import datetime, timedelta

# 添加项目路径到系统路径
_conda = os.environ.get("LADDER_CONDA_PREFIX", r"D:\Annaconda\anaconda\envs\webots")
_extra = [
    _conda,
    rf"{_conda}\Library\mingw-w64\bin",
    rf"{_conda}\Library\usr\bin",
    rf"{_conda}\Library\bin",
    rf"{_conda}\Scripts",
    rf"{_conda}\bin",
]
os.environ["PATH"] = ";".join(_extra) + ";" + os.environ.get("PATH", "")

_CUR_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_CUR_DIR, os.pardir, os.pardir))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

_CFG_ENV_MAP = {
    "LADDER_METHOD": "method",
    "LADDER_SEED": "seed",
    "LADDER_ENV_SEED": "env_seed",
    "LADDER_MAX_EPISODES": "max_episodes",
    "LADDER_NUM_TEST_EPISODES": "num_test_episodes",
    "LADDER_CHECKPOINT_INTERVAL": "checkpoint_interval",
    "LADDER_SIGMA_MIN": "sigma_min",
    "LADDER_SIGMA_MAX": "sigma_max",
    "LADDER_INITIAL_SIGMA": "initial_sigma",
    "PJE_START_STAGE": "pje_start_stage",
    "PJE_FIXED_STAGE_EPISODES": "pje_fixed_stage_episodes",
    "PJE_GATE_WINDOW": "pje_gate_window",
    "PJE_GATE_MIN_SUCCESSES": "pje_gate_min_successes",
    "PJE_GATE_MIN_DISTANCE_MEAN": "pje_gate_min_distance_mean",
    "PJE_GATE_MIN_IMPROVEMENT": "pje_gate_min_improvement",
    "PJE_GATE_PATIENCE": "pje_gate_patience",
}


def _apply_webots_pilot_defaults():
    """Load the active single-run pilot config before importing PPO_episoid_1.

    Webots may launch the controller process without inheriting environment
    variables from the user's shell.  The JSON file is therefore the default
    selection mechanism for GUI-launched runs.  Explicit environment
    variables still take precedence, which keeps CLI reproduction possible.
    """
    cfg_path = os.environ.get("LADDER_RUN_CONFIG") or os.path.join(
        _PROJECT_ROOT, "python_scripts", "PPO", "pilot_config.json")
    try:
        with open(cfg_path, "r", encoding="utf-8-sig") as f:
            cfg = json.load(f)
    except FileNotFoundError:
        return
    for env_name, key in _CFG_ENV_MAP.items():
        value = cfg.get(key)
        if value is not None and not os.environ.get(env_name):
            os.environ[env_name] = str(value)
    print("Webots run config: %s -> method=%s seed=%s max_episodes=%s tests=%s" % (
        cfg_path, os.environ.get("LADDER_METHOD"), os.environ.get("LADDER_SEED"),
        os.environ.get("LADDER_MAX_EPISODES"),
        os.environ.get("LADDER_NUM_TEST_EPISODES")))


_apply_webots_pilot_defaults()

from python_scripts.DQN import DQN_episoid
from python_scripts.PPO import PPO_episoid_1
from python_scripts.SAC import SAC_episoid
from python_scripts.Project_config import path_list
from python_scripts import experiment_automation as automation


def _apply_sequence_values(values):
    """Set all PPO/pilot environment variables for one queued experiment."""
    for env_name, key in _CFG_ENV_MAP.items():
        if key in values and values[key] is not None:
            os.environ[env_name] = str(values[key])
    os.environ.pop("LADDER_RUN_ID", None)


def _format_time(dt):
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def _run_pilot_sequence():
    """Run queued pilots sequentially in this controller process.

    Webots remains connected to the same Environment object.  Only the PPO
    module, networks, optimizer and run directory are rebuilt for each arm;
    no Webots restart or manual config edit is required.
    """
    seq_path = os.environ.get("LADDER_SEQUENCE_CONFIG") or os.path.join(
        _PROJECT_ROOT, "python_scripts", "PPO", "pilot_sequence.json")
    cfg = automation.load_json(seq_path)
    if not cfg or not cfg.get("enabled"):
        return None

    group = str(cfg.get("group", "cis-v6-pilot-sequence"))
    status_path = automation.resolve_path(cfg.get(
        "status_file", "docs/CIS_evidence/pilot_automation_status.json"))
    now = datetime.now()
    state = automation.load_json(status_path, default=None)
    if not state or state.get("group") != group:
        state = {
            "group": group,
            "sequence_file": seq_path,
            "state": "initialized",
            "started_at": _format_time(now),
            "updated_at": _format_time(now),
            "current": None,
            "completed": [],
            "stop_reason": None,
        }
        automation.save_json(status_path, state)
    if state.get("state") in {
            "stopped_needs_attention", "crashed_needs_attention",
            "pilot_sequence_complete_ready_for_full_review",
            "pilot_sequence_complete_no_gate1"}:
        print("PILOT AUTOMATION: already stopped; status=%s. "
              "Inspect %s before restarting." % (state.get("state"), status_path))
        return None

    defaults = dict(cfg.get("defaults", {}))
    expected = cfg.get("expected", {})
    experiments = list(cfg.get("experiments", []))
    completed_idx = {int(c.get("sequence_index", -1)) for c in state.get("completed", [])}
    env = None
    for idx, item in enumerate(experiments):
        if idx in completed_idx:
            continue
        values = dict(defaults)
        values.update({k: v for k, v in item.items()
                       if k not in {"role", "estimated_minutes", "note"}})
        method = values.get("method")
        if not method:
            raise ValueError("pilot_sequence item %d has no method" % idx)
        _apply_sequence_values(values)
        seed = values.get("seed", 0)
        env_seed = values.get("env_seed", 0)
        started = datetime.now()
        run_id = "%s_seed%s_envseed%s_%s" % (
            method, seed, env_seed, started.strftime("%Y%m%d_%H%M%S"))
        os.environ["LADDER_RUN_ID"] = run_id
        est_min = float(item.get("estimated_minutes", 120))
        state["state"] = "running"
        state["updated_at"] = _format_time(started)
        state["current"] = {
            "sequence_index": idx,
            "method": method,
            "role": item.get("role", "control"),
            "run_id": run_id,
            "started_at": _format_time(started),
            "estimated_minutes": est_min,
            "estimated_finish_at": _format_time(started + timedelta(minutes=est_min)),
            "expected_episodes": int(values.get("max_episodes", 10000)),
            "expected_checkpoints": int(values.get("max_episodes", 10000)) // max(1, int(values.get("checkpoint_interval", 200))),
            "status": "running",
        }
        automation.save_json(status_path, state)
        print("\n" + "=" * 70)
        print("PILOT AUTOMATION %d/%d: method=%s role=%s run_id=%s" % (
            idx + 1, len(experiments), method, item.get("role", "control"), run_id))
        print("Expected finish approx: %s" % state["current"]["estimated_finish_at"])
        print("=" * 70)

        try:
            # Re-bind method globals in the entry module while keeping the
            # Webots Environment object and controller process alive.
            entry_module = importlib.reload(PPO_episoid_1)
            result = entry_module.PPO_episoid_1(env=env)
            if isinstance(result, tuple) and len(result) >= 2 and result[1] is not None:
                env = result[1]
        except KeyboardInterrupt:
            state["state"] = "stopped_by_keyboard"
            state["updated_at"] = _format_time(datetime.now())
            state["current"]["status"] = "keyboard_interrupt"
            state["stop_reason"] = "keyboard_interrupt"
            automation.save_json(status_path, state)
            raise
        except Exception as exc:
            state["state"] = "crashed_needs_attention"
            state["updated_at"] = _format_time(datetime.now())
            state["current"]["status"] = "crashed"
            state["current"]["error"] = repr(exc)
            state["stop_reason"] = "exception: " + repr(exc)
            automation.save_json(status_path, state)
            print("PILOT AUTOMATION: exception in %s; queue stopped." % method)
            traceback.print_exc()
            return env

        finished = datetime.now()
        run_dir = os.path.join(_PROJECT_ROOT, "python_scripts", "PPO", "runs", run_id)
        try:
            summary = automation.analyze_run_dir(run_dir)
            verdict = automation.judge_pilot(
                summary, item.get("role", "control"),
                expected_episodes=int(expected.get("episodes", 10000)),
                expected_checkpoints=int(expected.get("checkpoints", 50)),
                min_improvement=float(expected.get("min_improvement", 0.002)),
                invalid_rate_cap=float(expected.get("invalid_rate_cap", 0.05)),
            )
            error = None
        except Exception as exc:
            # A missing/partial log is itself a stop condition and must be
            # reported rather than silently moving to the next method.
            summary = {"error": repr(exc)}
            verdict = {"decision": "stop_analysis_error",
                       "signal": "integrity_failure", "issues": [repr(exc)]}
            error = traceback.format_exc()
            traceback.print_exc()
        entry = {
            "sequence_index": idx,
            "method": method,
            "role": item.get("role", "control"),
            "run_id": run_id,
            "started_at": _format_time(started),
            "finished_at": _format_time(finished),
            "estimated_minutes": est_min,
            "summary": summary,
            "verdict": verdict,
        }
        state["completed"].append(entry)
        state["updated_at"] = _format_time(finished)
        state["current"]["status"] = "completed"
        state["current"]["finished_at"] = _format_time(finished)
        decision = verdict.get("decision", "")
        print("PILOT AUTOMATION: %s finished: %s" % (method, decision))
        if decision.startswith("stop_"):
            state["state"] = "stopped_needs_attention"
            state["stop_reason"] = {
                "method": method, "decision": decision,
                "signal": verdict.get("signal"), "issues": verdict.get("issues", []),
                "analysis_error": error,
            }
            automation.save_json(status_path, state)
            print("PILOT AUTOMATION: stopped; no next method launched.")
            return env
        state["state"] = "switching"
        automation.save_json(status_path, state)
        # release old networks/optimizer memory before constructing next arm
        try:
            import gc
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        except Exception:
            pass

    gate = automation.summarize_sequence(state.get("completed", []))
    state["gate"] = gate
    state["updated_at"] = _format_time(datetime.now())
    state["current"] = None
    state["state"] = ("pilot_sequence_complete_ready_for_full_review"
                      if gate.get("gate1_passed")
                      else "pilot_sequence_complete_no_gate1")
    automation.save_json(status_path, state)
    print("\nPILOT AUTOMATION: queue complete. state=%s gate=%s" % (
        state["state"], gate))
    return env


def main():
    cfg=automation.load_json(os.environ.get("LADDER_SEQUENCE_CONFIG") or os.path.join(
        _PROJECT_ROOT, "python_scripts", "PPO", "pilot_sequence.json"))
    if cfg and cfg.get("enabled"):
        print("将使用PPO进行自动化pilot队列")
        _run_pilot_sequence()
    else:
        print("将使用PPO进行训练")
        PPO_episoid_1.PPO_episoid_1()


if __name__ == '__main__':
    print("_________")
    with open(path_list['resetFlag'], 'r+') as file:
        file.write('1')
    main()
