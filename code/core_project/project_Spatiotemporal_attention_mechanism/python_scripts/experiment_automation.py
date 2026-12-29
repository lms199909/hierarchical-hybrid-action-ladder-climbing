"""Pure data helpers for the no-restart CIS pilot queue.

These functions do not start Webots or agent processes; they only read the
existing catch_log JSON and decide whether the next pilot may be launched by
the in-controller orchestrator in ``controllers/Train_main/Train_main.py``.
"""
import json
import os
from datetime import datetime


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE_ROOT = os.path.abspath(os.path.join(PROJECT_ROOT, "..", "..", ".."))


def resolve_path(path):
    if os.path.isabs(path):
        return path
    return os.path.join(WORKSPACE_ROOT, path)


def load_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _mean(values):
    return sum(values) / len(values) if values else None


def analyze_run_dir(run_dir):
    """Read catch_log_1.json and return the pilot G1 summary."""
    log_path = os.path.join(run_dir, "catch_log", "catch_log_1.json")
    with open(log_path, "r", encoding="utf-8") as f:
        d = json.load(f)
    returns = [float(x) for x in d.get("return_all", [])]
    distances = [float(x) for x in d.get("min_distance", []) if x is not None]
    steps = [int(x) for x in d.get("episode_steps", [])]
    invalid = int((d.get("invalid_attempts") or [0])[-1])
    success_counts = [int(x) for x in d.get("success_count", [])]
    eval_valid = [int(x) for x in d.get("eval_valid_episodes", [])]
    eval_attempted = [int(x) for x in d.get("eval_attempted_episodes", [])]
    eval_early = [int(x) for x in d.get("eval_early_failures", [])]
    eval_invalid_init = [int(x) for x in d.get("eval_invalid_init_failures", [])]
    first = distances[:100]
    last = distances[-100:]
    first_mean = _mean(first)
    last_mean = _mean(last)
    improvement = ((first_mean - last_mean) if
                   (first_mean is not None and last_mean is not None) else 0.0)
    return {
        "run_id": os.path.basename(os.path.normpath(run_dir)),
        "log_mtime": datetime.fromtimestamp(os.path.getmtime(log_path)).strftime("%Y-%m-%d %H:%M:%S"),
        "valid_episodes": len(returns),
        "invalid_attempts": invalid,
        "invalid_rate": (invalid / float(len(returns) + invalid)) if (len(returns) + invalid) else None,
        "training_successes": sum(int(x) for x in d.get("goal", [])),
        "checkpoints": len(success_counts),
        "deterministic_successes": sum(success_counts),
        "deterministic_tests": sum(eval_valid),
        "eval_attempted": sum(eval_attempted),
        "eval_early_failures": sum(eval_early),
        "eval_invalid_init": sum(eval_invalid_init),
        "mean_return": _mean(returns),
        "mean_episode_steps": _mean(steps),
        "min_distance_mean": _mean(distances),
        "min_distance_first100_mean": first_mean,
        "min_distance_last100_mean": last_mean,
        "min_distance_improvement": improvement,
        "pje_stages": sorted(set(d.get("pje_stage", []))),
        "sigma_last": (d.get("actual_sigma_mean_shoulder") or [None])[-1],
    }


def judge_pilot(summary, role, expected_episodes=10000,
                expected_checkpoints=50, min_improvement=0.002,
                invalid_rate_cap=0.05):
    """Classify a pilot and say whether the automated queue should continue.

    Integrity failures always stop.  A primary method with no deterministic
    success and no learning signal stops the queue; a weak positive signal
    continues only to collect the remaining controls, but never counts as a
    G1 pass by itself.  Controls never stop the queue by merely being zero
    (the 2026-12-25 shared baseline already established that null).
    """
    issues = []
    if int(summary.get("valid_episodes", 0)) < int(expected_episodes):
        issues.append("incomplete_valid_episodes")
    if int(summary.get("checkpoints", 0)) < int(expected_checkpoints):
        issues.append("incomplete_checkpoints")
    invalid_rate = summary.get("invalid_rate")
    if invalid_rate is not None and invalid_rate > invalid_rate_cap:
        issues.append("invalid_rate_above_%.1f%%" % (100.0 * invalid_rate_cap))
    if (summary.get("deterministic_tests") or 0) < expected_checkpoints * 100:
        issues.append("too_few_deterministic_tests")
    if issues:
        return {"decision": "stop_integrity", "signal": "integrity_failure",
                "issues": issues}

    det = int(summary.get("deterministic_successes", 0)) > 0
    train = int(summary.get("training_successes", 0)) > 0
    improved = float(summary.get("min_distance_improvement", 0.0)) >= min_improvement
    if det:
        signal = "deterministic_success"
    elif train or improved:
        signal = "weak_signal"
    else:
        signal = "no_signal"

    if role == "primary":
        if det:
            decision = "continue_primary_success"
        elif signal == "weak_signal":
            decision = "continue_primary_weak_signal"
        else:
            decision = "stop_primary_no_signal"
    else:
        decision = "continue_control"
    return {"decision": decision, "signal": signal, "issues": []}


def summarize_sequence(completed, stop_reason=None):
    primary = [c for c in completed if c.get("role") == "primary"]
    has_det = any(int(c.get("summary", {}).get("deterministic_successes", 0)) > 0
                  for c in primary)
    return {
        "pilot_count": len(completed),
        "primary_count": len(primary),
        "any_primary_deterministic_success": bool(has_det),
        "gate1_passed": bool(has_det),
        "stop_reason": stop_reason,
    }
