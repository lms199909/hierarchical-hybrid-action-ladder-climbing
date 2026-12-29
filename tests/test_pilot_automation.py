"""CPU tests for the no-restart pilot queue decision logic (no Webots)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "code" / "core_project" / "project_Spatiotemporal_attention_mechanism"
sys.path.insert(0, str(PROJECT))

from python_scripts import experiment_automation as auto  # noqa: E402
import python_scripts.Project_config as PC  # noqa: E402
import torch  # noqa: E402

PC.device = "cpu"
torch.set_num_threads(2)


def _summary(**kw):
    base = dict(valid_episodes=10000, invalid_attempts=0, invalid_rate=0.0,
                training_successes=0, checkpoints=50,
                deterministic_successes=0, deterministic_tests=5000,
                eval_attempted=5000, eval_early_failures=0,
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
            "return_all": [2.0] * 10000, "goal": [0] * 10000,
            "invalid_attempts": [0, 0], "min_distance": [0.1] * 5000 + [0.05] * 5000,
            "episode_steps": [19] * 10000, "success_count": [0] * 50,
            "eval_valid_episodes": [100] * 50, "eval_attempted_episodes": [100] * 50,
            "eval_early_failures": [0] * 50, "eval_invalid_init_failures": [0] * 50,
            "pje_stage": [0] * 2, "actual_sigma_mean_shoulder": [0.15],
        }
        with open(os.path.join(logdir, "catch_log_1.json"), "w", encoding="utf-8") as f:
            json.dump(data, f)
        summary = auto.analyze_run_dir(td)
        assert summary["valid_episodes"] == 10000
        assert summary["deterministic_successes"] == 0
        assert summary["min_distance_improvement"] > 0.0
    seq = auto.load_json(PROJECT / "python_scripts" / "PPO" / "pilot_sequence.json")
    assert seq["enabled"] is True
    assert seq["defaults"]["max_episodes"] == 10000
    assert seq["expected"]["episodes"] == 10000
    assert seq["expected"]["checkpoints"] == 50
    methods = [e["method"] for e in seq["experiments"]]
    assert methods == [
        "single_agent20", "single_agent20",
        "joint_independent", "joint_independent",
        "mchsa", "mchsa",
        "hyper_id_shared", "hyper_id_shared",
        "limb_shared", "pje_shared", "pje_fixed",
    ]
    assert len(methods) == 11
    assert methods.count("single_agent20") == 2
    assert methods.count("joint_independent") == 2
    assert methods.count("mchsa") == 2
    assert methods.count("hyper_id_shared") == 2
    assert all(e["role"] == "diagnostic" for e in seq["experiments"])
    assert seq["experiments"][0]["sigma_max"] == 0.313
    assert seq["experiments"][1]["sigma_max"] == 0.15
    assert [e["sigma_max"] for e in seq["experiments"][2:8]] == [0.313, 0.15] * 3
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


def test_matched_sigma_budget_override():
    """Single-agent and 20-agent actors must honour the same sigma budget."""
    import os
    from python_scripts.PPO.PPO_PPOnet_mchsa import ActorCritic as MCHSA
    from python_scripts.PPO.PPO_PPOnet_joint_independent import ActorCritic as Indep
    from python_scripts.PPO.PPO_PPOnet_attention_main_cbam import ActorCritic as Single
    keys = ["LADDER_SIGMA_MIN", "LADDER_SIGMA_MAX", "LADDER_INITIAL_SIGMA"]
    old = {k: os.environ.get(k) for k in keys}
    try:
        torch.manual_seed(3)
        frames = torch.rand(2, 1, 128, 128)
        states = torch.rand(2, 20) * 2 - 1
        for mn, mx, init in [(0.02, 0.15, 0.15), (0.02, 0.313, 0.313)]:
            os.environ["LADDER_SIGMA_MIN"] = str(mn)
            os.environ["LADDER_SIGMA_MAX"] = str(mx)
            os.environ["LADDER_INITIAL_SIGMA"] = str(init)
            for cls in (MCHSA, Indep, Single):
                torch.manual_seed(3)
                model = cls(20).eval()
                with torch.no_grad():
                    _, sigma, _ = model.forward_sequence(frames, states)
                assert float(sigma.min()) >= mn - 1e-5
                assert float(sigma.max()) <= mx + 1e-5
                assert abs(float(sigma.mean()) - init) < 1e-3, (cls, sigma.mean())
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    print("PASS matched_sigma_budget_override")


if __name__ == "__main__":
    test_sequence_gate_decisions()
    test_analyze_run_and_sequence_config()
    test_every_queue_method_module_exposes_ppo()
    test_matched_sigma_budget_override()
    print("ALL PILOT AUTOMATION TESTS PASSED")
