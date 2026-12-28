"""CPU tests for the no-restart pilot queue decision logic (no Webots)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "code" / "core_project" / "project_Spatiotemporal_attention_mechanism"
sys.path.insert(0, str(PROJECT))

from python_scripts import experiment_automation as auto  # noqa: E402


def _summary(**kw):
    base = dict(valid_episodes=2000, invalid_attempts=0, invalid_rate=0.0,
                training_successes=0, checkpoints=10,
                deterministic_successes=0, deterministic_tests=1000,
                eval_attempted=1000, eval_early_failures=0,
                eval_invalid_init=0, min_distance_improvement=0.0,
                pje_stages=[0, 1, 2, 3], sigma_last=0.15)
    base.update(kw)
    return base


def test_sequence_gate_decisions():
    assert auto.judge_pilot(_summary(), "control")["decision"] == "continue_control"
    assert auto.judge_pilot(_summary(), "primary")["decision"] == "stop_primary_no_signal"
    weak = _summary(training_successes=1, min_distance_improvement=0.003)
    assert auto.judge_pilot(weak, "primary")["decision"] == "continue_primary_weak_signal"
    strong = _summary(deterministic_successes=2)
    assert auto.judge_pilot(strong, "primary")["decision"] == "continue_primary_success"
    bad = _summary(valid_episodes=10, checkpoints=1, invalid_rate=0.3)
    assert auto.judge_pilot(bad, "control")["decision"] == "stop_integrity"
    gate_fail = auto.summarize_sequence([
        {"role": "primary", "summary": _summary()},
        {"role": "control", "summary": _summary()},
    ])
    assert gate_fail["gate1_passed"] is False
    gate_pass = auto.summarize_sequence([
        {"role": "primary", "summary": _summary(deterministic_successes=1)},
    ])
    assert gate_pass["gate1_passed"] is True
    print("PASS sequence_gate_decisions")


def test_analyze_run_and_sequence_config():
    import json
    import tempfile
    import os
    with tempfile.TemporaryDirectory() as td:
        logdir = os.path.join(td, "catch_log")
        os.makedirs(logdir)
        data = {
            "return_all": [2.0] * 2000, "goal": [0] * 2000,
            "invalid_attempts": [0, 0], "min_distance": [0.1] * 100 + [0.05] * 100,
            "episode_steps": [19] * 2000, "success_count": [0] * 10,
            "eval_valid_episodes": [100] * 10, "eval_attempted_episodes": [100] * 10,
            "eval_early_failures": [0] * 10, "eval_invalid_init_failures": [0] * 10,
            "pje_stage": [0] * 2, "actual_sigma_mean_shoulder": [0.15],
        }
        with open(os.path.join(logdir, "catch_log_1.json"), "w", encoding="utf-8") as f:
            json.dump(data, f)
        summary = auto.analyze_run_dir(td)
        assert summary["valid_episodes"] == 2000
        assert summary["deterministic_successes"] == 0
        assert summary["min_distance_improvement"] > 0.0
    seq = auto.load_json(PROJECT / "python_scripts" / "PPO" / "pilot_sequence.json")
    assert seq["enabled"] is True
    methods = [e["method"] for e in seq["experiments"]]
    assert methods[0] == "mchsa" and "pje_shared" in methods and "mchsa_pje" in methods
    assert seq["experiments"][0]["role"] == "primary"
    assert "mappo20_shared" not in methods and "pje_fixed" not in methods
    print("PASS analyze_run_and_sequence_config")


def test_every_queue_method_module_exposes_ppo():
    """Train_main imports PPO and ActorCritic from each selected module."""
    import importlib
    from python_scripts.PPO.PPO_episoid_1 import _METHOD_MODULES
    for method in ["mchsa", "hyper_id_shared", "joint_independent",
                   "limb_shared", "single_agent20", "pje_shared", "mchsa_pje"]:
        mod = importlib.import_module(_METHOD_MODULES[method])
        assert hasattr(mod, "PPO"), method
        assert hasattr(mod, "ActorCritic"), method
    print("PASS every_queue_method_module_exposes_ppo")


if __name__ == "__main__":
    test_sequence_gate_decisions()
    test_analyze_run_and_sequence_config()
    test_every_queue_method_module_exposes_ppo()
    print("ALL PILOT AUTOMATION TESTS PASSED")
