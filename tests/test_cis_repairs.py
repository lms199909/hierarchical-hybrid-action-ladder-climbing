"""Fast CPU regression checks for the 2026-12-23 CIS repair changes.

Run from the workspace root:
    python tests/test_cis_repairs.py

The checks deliberately do not start Webots. They cover the mathematical
properties that were broken in upstream 714181ea: CBAM main, 20-node graph,
non-degenerate attention, causal temporal fusion, online/sequence parity and
old/new log-prob parity inside the PPO update.
"""
import os
import sys
from pathlib import Path
import ast

import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "code" / "core_project" / "project_Spatiotemporal_attention_mechanism"
sys.path.insert(0, str(PROJECT))

import python_scripts.Project_config as PC  # noqa: E402

PC.device = "cpu"                         # force CPU for this fast audit
torch.set_num_threads(2)

from python_scripts.PPO.PPO_PPOnet_attention_main_cbam import ActorCritic, PPO  # noqa: E402
from python_scripts.PPO.graph_topology import validate_topology  # noqa: E402


def test_topology_and_main():
    info = validate_topology()
    assert info["num_nodes"] == 20 and info["num_undirected_edges"] == 25
    torch.manual_seed(0)
    m = ActorCritic(1).eval()
    assert type(m.image_spatial_encoder).__name__ == "ImageSpatialAttentionEncoder"
    assert any("cbam" in n.lower() for n, _ in m.named_modules())
    assert m.state_temporal_projector.net[0].in_features == 20
    assert tuple(m.create_edge_index().shape) == (2, 50)
    assert tuple(m.creat_x(torch.rand(1, 20)).shape) == (1, 20, 1)
    print("PASS topology_and_main params=%d" % sum(p.numel() for p in m.parameters()))


def test_entry_has_no_local_os_shadowing():
    """Regression for UnboundLocalError caused by a late local `import os`."""
    tree = ast.parse((PROJECT / "python_scripts" / "PPO" / "PPO_episoid_1.py").read_text(encoding="utf-8"))
    for fn in [n for n in tree.body if isinstance(n, ast.FunctionDef)]:
        for node in ast.walk(fn):
            if isinstance(node, ast.Import):
                assert not any(a.name == "os" for a in node.names), "local import os shadows module-level os"
    print("PASS entry_has_no_local_os_shadowing")


def test_tokens_and_attention_non_degenerate():
    torch.manual_seed(1)
    m = ActorCritic(1).eval()
    img = torch.rand(1, 1, 128, 128)
    st = torch.rand(1, 20) * 2 - 1
    with torch.no_grad():
        g, tok = m._encode_image(img)
        st_tok = m._encode_state_tokens(st)
        assert tuple(g.shape) == (1, 1, 32)
        assert tuple(tok.shape) == (1, 16, 32)
        assert tuple(st_tok.shape) == (1, 20, 32)
        sc = m.spatial_cross_attention
        _, w_img = sc.a_to_b(tok, st_tok, st_tok, need_weights=True)
        _, w_graph = sc.b_to_a(st_tok, tok, tok, need_weights=True)
        assert tuple(w_img.shape) == (1, 16, 20)
        assert tuple(w_graph.shape) == (1, 20, 16)
        assert w_graph.std().item() > 1e-7, "graph->image attention is still uniform"
        assert w_img.std().item() > 1e-7, "image->graph attention is degenerate"
        # Temporal causal cross-attention: T tokens each direction.
        frames = torch.rand(3, 1, 128, 128)
        states = torch.rand(3, 20) * 2 - 1
        gg, _ = m._encode_image(frames)
        stt = m._encode_state_tokens(states)
        h_img = m.image_temporal_encoder.forward_sequence(gg.reshape(1, 3, -1))
        h_st = m.state_temporal_encoder.forward_sequence(m.state_temporal_projector(states).reshape(1, 3, -1))
        mask = m._causal_temporal_mask(3, frames)
        _, wt = m.temporal_cross_attention.a_to_b(h_img, h_st, h_st, attn_mask=mask, need_weights=True)
        assert tuple(wt.shape) == (1, 3, 3)
        # row 0 can only look at key 0; later rows see >1 key with nonuniform weights.
        assert torch.all(wt[0, 0, 1:] < 1e-12)
        assert torch.count_nonzero(wt[0, 2] > 1e-9).item() > 1
        assert wt[0, 2, :3].std().item() > 1e-7
    print("PASS tokens_and_attention_non_degenerate")


def test_online_sequence_and_causality():
    torch.manual_seed(2)
    m = ActorCritic(1).eval()
    frames = torch.rand(4, 1, 128, 128)
    states = torch.rand(4, 20) * 2 - 1
    m.reset_buffer()
    with torch.no_grad():
        online = [m(frames[t:t + 1], states[t:t + 1]) for t in range(4)]
    # online forward must fill exactly one frame per call
    assert len(m.buffer_img) == 4 and len(m.buffer_state) == 4
    m.reset_buffer()
    with torch.no_grad():
        seq = m.forward_sequence(frames, states)
    assert len(m.buffer_img) == 0 and len(m.buffer_state) == 0
    for t in range(4):
        for j in range(3):
            gap = float((online[t][j] - seq[j][t]).abs().max())
            assert gap < 1e-5, (t, j, gap)
    # causal: changing future frames leaves earlier outputs unchanged
    frames2 = frames.clone()
    frames2[-1] = torch.rand_like(frames2[-1]) * 4
    with torch.no_grad():
        seq2 = m.forward_sequence(frames2, states)
    assert float((seq[0][:3] - seq2[0][:3]).abs().max()) < 1e-7
    assert float((seq[0][3] - seq2[0][3]).abs().max()) > 0.0
    print("PASS online_sequence_parity_and_causality maxgap=%.2e" % max(
        float((online[t][j] - seq[j][t]).abs().max()) for t in range(4) for j in range(3)))


def test_ppo_replay_logp_parity():
    torch.manual_seed(3)
    ppo = PPO(ActorCritic(1), 1, lr=1e-4, update_epochs=1,
              minibatch_size=2, entropy_coef=0.01, device="cpu")
    rng = np.random.RandomState(3)
    episodes = [
        [rng.rand(128, 128).astype(np.float32) for _ in range(3)],
        [rng.rand(128, 128).astype(np.float32) for _ in range(2)],
    ]
    for eid, imgs in enumerate(episodes, 1):
        ppo.reset_temporal_buffers()
        for t, im in enumerate(imgs):
            st = (rng.rand(20) * 2 - 1).tolist()
            a, logp, value = ppo.choose_action(im, st, deterministic=False)
            ppo.store_transition_catch(
                im, st, a, logp, reward=0.1 * t, value=value,
                done=(t == len(imgs) - 1), episode_id=eid, timestep=t,
            )
        ppo.finish_path(last_value=0.0)
    assert len(ppo.buf_rewards) == 5 and len(ppo.buf_adv) == 5
    # Independent pre-update comparison using the current policy replay.
    ppo.policy.eval()
    with torch.no_grad():
        for eid in (1, 2):
            ids = [i for i, x in enumerate(ppo.buf_episode_ids) if x == eid]
            im_t = torch.stack([ppo.buf_obs_img[i].float().unsqueeze(0) for i in ids])
            st_t = torch.stack([ppo.buf_obs_state[i] for i in ids])
            mu, sigma, _ = ppo.policy.forward_sequence(im_t, st_t)
            old = torch.tensor([ppo.buf_logp[i] for i in ids]).view(-1, 1)
            acts = torch.stack([ppo.buf_actions[i] for i in ids]).view(-1, 1)
            new = ppo.log_prob_tanh_action(mu, sigma, acts * 2.0)
            gap = float((new - old).abs().max())
            assert gap < 1e-4, gap
    stats = ppo.learn()
    assert stats.get("first_logp_gap") is not None
    assert stats["first_logp_gap"] < 1e-4, stats
    assert len(ppo.buf_rewards) == 0 and len(ppo.buf_episode_ids) == 0
    assert all(torch.equal(a, b) for a, b in zip(ppo.policy.state_dict().values(),
                                                ppo.policy_old.state_dict().values()))
    print("PASS ppo_replay_logp_parity gap=%.2e" % stats["first_logp_gap"])


def test_single_agent_joint_action_ppo():
    """USR-01 building block: one PPO optimizes a 2-D [shoulder, arm] action."""
    torch.manual_seed(4)
    ppo = PPO(ActorCritic(2), 2, lr=1e-4, update_epochs=1,
              minibatch_size=2, entropy_coef=0.01, device="cpu")
    rng = np.random.RandomState(4)
    ppo.reset_temporal_buffers()
    for t in range(2):
        im = rng.rand(128, 128).astype(np.float32)
        st = (rng.rand(20) * 2 - 1).tolist()
        action, logp, value = ppo.choose_action(im, st, deterministic=False)
        assert np.asarray(action).reshape(-1).size == 2
        ppo.store_transition_catch(im, st, action, logp, reward=0.1 * t,
                                   value=value, done=(t == 1),
                                   episode_id=1, timestep=t)
    ppo.finish_path(last_value=0.0)
    stats = ppo.learn()
    assert stats.get("first_logp_gap") is not None and stats["first_logp_gap"] < 1e-4
    assert len(ppo.buf_rewards) == 0
    print("PASS single_agent_joint_action_ppo gap=%.2e" % stats["first_logp_gap"])


def test_shared_20agent_policy():
    """The per-servo 20-agent main: shared actor + centralized critic."""
    from python_scripts.PPO.PPO_PPOnet_multiagent20 import ActorCritic as Agents20
    from python_scripts.PPO.PPO_PPOnet_attention4_1 import PPO as PPOBase

    torch.manual_seed(5)
    m = Agents20(20).eval()
    torch.manual_seed(5)
    frames = torch.rand(3, 1, 128, 128)
    states = torch.rand(3, 20) * 2 - 1
    with torch.no_grad():
        mu, sigma, value = m.forward_sequence(frames, states)
    assert tuple(mu.shape) == (3, 20) and tuple(sigma.shape) == (3, 20)
    assert tuple(value.shape) == (3, 1)
    assert torch.isfinite(mu).all() and torch.isfinite(sigma).all()
    # Fresh actor starts at the zero residual action (holds measured pose).
    assert float(mu.abs().max()) == 0.0
    # Per-agent sigma must stay inside the configured exploration bounds.
    assert float(sigma.min()) >= 0.02 - 1e-7 and float(sigma.max()) <= 0.15 + 1e-7
    # one shared actor head: every agent uses the same module parameters
    assert isinstance(m.agent_mu, torch.nn.Linear) and m.agent_mu.out_features == 1
    # Online and episode-replay paths must agree for the same prefix.
    m.reset_buffer()
    with torch.no_grad():
        online = [m(frames[t:t + 1], states[t:t + 1]) for t in range(3)]
    gap = max(float((online[t][j] - (mu, sigma, value)[j][t]).abs().max())
              for t in range(3) for j in range(3))
    assert gap < 1e-5, gap
    # PPO with 20-D joint action: the shared actor sees one log-prob per agent.
    m.reset_buffer()
    ppo = PPOBase(m, 20, lr=1e-4, update_epochs=1, minibatch_size=2,
                  entropy_coef=0.01, device="cpu")
    rng = np.random.RandomState(5)
    for t in range(2):
        im = rng.rand(128, 128).astype(np.float32)
        st = (rng.rand(20) * 2 - 1).tolist()
        action, logp, value_i = ppo.choose_action(im, st, deterministic=False)
        assert np.asarray(action).reshape(-1).size == 20
        ppo.store_transition_catch(im, st, action, logp, reward=0.1 * t,
                                   value=value_i, done=(t == 1),
                                   episode_id=1, timestep=t)
    ppo.finish_path(last_value=0.0)
    stats = ppo.learn()
    assert stats.get("first_logp_gap") is not None and stats["first_logp_gap"] < 1e-4
    # Logging must summarize the actual sigma/log-std outputs, not only bias.
    for key in ("actual_sigma_mean", "actual_sigma_min", "actual_sigma_max",
                "actual_log_std_mean", "actual_log_std_min", "actual_log_std_max"):
        assert key in stats, key
    assert stats["actual_sigma_min"] <= stats["actual_sigma_mean"] <= stats["actual_sigma_max"]
    assert stats["actual_sigma_min"] >= 0.02 - 1e-7
    assert stats["actual_sigma_max"] <= 0.15 + 1e-7
    assert abs(stats["mean_sigma"] - stats["actual_sigma_mean"]) < 1e-12
    # Extra stress test: even if the log-std head is driven to extremes, the
    # actual sigma stays in [0.02, 0.15].
    m2 = Agents20(20).eval()
    with torch.no_grad():
        m2.agent_log_std.weight.fill_(100.0)
        m2.agent_log_std.bias.fill_(100.0)
        _, sigma_hi, _ = m2.forward_sequence(frames[:2], states[:2])
        assert float(sigma_hi.min()) >= 0.02 - 1e-7 and float(sigma_hi.max()) <= 0.15 + 1e-7
        m2.agent_log_std.weight.fill_(-100.0)
        m2.agent_log_std.bias.fill_(-100.0)
        _, sigma_lo, _ = m2.forward_sequence(frames[:2], states[:2])
        assert float(sigma_lo.min()) >= 0.02 - 1e-7 and float(sigma_lo.max()) <= 0.15 + 1e-7
    print("PASS shared_20agent_policy gap=%.2e sigma[%.3f,%.3f,%.3f]" % (
        stats["first_logp_gap"], stats["actual_sigma_min"],
        stats["actual_sigma_mean"], stats["actual_sigma_max"]))


def test_safe_20joint_target_mapping():
    """Pilot-2 fix: all 20 targets must remain inside the joint limits."""
    from python_scripts.Project_config import Darwin_config
    from python_scripts.PPO.graph_topology import JOINT_MIRROR_SIGNS
    from python_scripts.PPO.RobotRun20 import compute_safe_joint_targets
    limits = Darwin_config.limit
    state = [0.5 * (float(limits[i][0]) + float(limits[i][1])) for i in range(20)]
    rng = np.random.RandomState(7)
    for _ in range(10):
        actions = rng.uniform(-0.5, 0.5, size=20)
        targets, deltas, outside, clipped = compute_safe_joint_targets(
            state, actions, limits, action_scale=0.2, delta_limit=0.1)
        assert np.asarray(targets).size == 20
        for i in range(20):
            assert limits[i][0] + 1e-4 - 1e-9 <= targets[i] <= limits[i][1] - 1e-4 + 1e-9
            assert abs(targets[i] - state[i]) <= 0.1 + 1e-9
        # A target pushed to the boundary must be recorded as clipped.
        edge = list(state)
        edge[0] = limits[0][1] - 0.001
        _, _, _, cleared_clip = compute_safe_joint_targets(
            edge, [0.5] + [0.0] * 19, limits)
        assert 0 in cleared_clip
    # Mirror symmetry: the same canonical positive action for both sides must
    # give opposite numeric joint increments, because the Darwin left/right
    # hinge axes are mirrored.
    zero_state = [0.0] * 20
    same_action = [0.05] * 20
    targets, deltas, _, _ = compute_safe_joint_targets(
        zero_state, same_action, limits, mirror_sign=JOINT_MIRROR_SIGNS)
    for r, l in [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9),
                 (10, 11), (12, 13), (14, 15), (16, 17)]:
        assert abs(deltas[r] + deltas[l]) < 1e-12, (r, l, deltas[r], deltas[l])
    print("PASS safe_20joint_target_mapping + mirror_symmetry")


def test_failure_penalty_is_monotone_with_attempt_length():
    """Longer failure attempts must be strictly better than earlier ones."""
    from python_scripts.PPO.reward_utils import (
        failure_penalty, failure_should_be_penalized, time_cost_per_step,
    )
    totals = [failure_penalty(s) + s * time_cost_per_step() for s in range(20)]
    assert all(totals[i] < totals[i + 1] for i in range(19)), totals
    assert failure_penalty(0) < failure_penalty(5) < failure_penalty(18) < failure_penalty(19)
    assert failure_penalty(19) == -6.0
    assert time_cost_per_step() == 0.01
    # Horizon timeout without contact must also be a penalized failure,
    # even when the environment leaves done=0.
    assert failure_should_be_penalized(0, 0, 18, 19) is True
    assert failure_should_be_penalized(1, 0, 5, 19) is True
    assert failure_should_be_penalized(0, 0, 17, 19) is False
    assert failure_should_be_penalized(1, 1, 5, 19) is False
    print("PASS failure_penalty_is_monotone_with_attempt_length")


def test_cis_innovation_actor_variants():
    """C1/C2 plan actors: MCHSA, ID-hypernet, independent and limb-shared."""
    from python_scripts.PPO.PPO_PPOnet_multiagent20 import ActorCritic as Shared
    from python_scripts.PPO.PPO_PPOnet_mchsa import (
        ActorCritic as MCHSA, HyperIdActorCritic, NoRoleActorCritic,
    )
    from python_scripts.PPO.PPO_PPOnet_joint_specialization import (
        IndependentJointActorCritic, LimbSharedActorCritic,
    )
    from python_scripts.PPO.joint_descriptors import (
        joint_role_descriptors, agent_id_descriptors, LIMB_GROUP_IDS,
    )
    from python_scripts.PPO.pje_utils import (
        active_action_mask, stage_for_episode, PjeProgressGate,
    )

    torch.manual_seed(11)
    shared = Shared(20).eval()
    variants = {
        "mchsa": MCHSA(20).eval(),
        "hyper_id": HyperIdActorCritic(20).eval(),
        "no_role": NoRoleActorCritic(20).eval(),
        "joint_independent": IndependentJointActorCritic(20).eval(),
        "limb_shared": LimbSharedActorCritic(20).eval(),
    }
    shared_params = sum(p.numel() for p in shared.parameters())
    assert tuple(joint_role_descriptors().shape) == (20, 20)
    assert tuple(agent_id_descriptors().shape) == (20, 20)
    assert len(LIMB_GROUP_IDS) == 20
    frames = torch.rand(3, 1, 128, 128)
    states = torch.rand(3, 20) * 2 - 1
    for name, model in variants.items():
        with torch.no_grad():
            mu, sigma, value = model.forward_sequence(frames, states)
        assert tuple(mu.shape) == (3, 20) and tuple(sigma.shape) == (3, 20), name
        assert tuple(value.shape) == (3, 1), name
        assert torch.isfinite(mu).all() and torch.isfinite(sigma).all(), name
        assert float(mu.abs().max()) == 0.0, name  # zero-action start
        assert float(sigma.min()) >= 0.02 - 1e-7, name
        assert float(sigma.max()) <= 0.15 + 1e-7, name
        nparams = sum(p.numel() for p in model.parameters())
        print("  %s params=%d" % (name, nparams))
    assert hasattr(variants["mchsa"], "role_hyper")
    assert tuple(variants["mchsa"].agent_descriptors.shape) == (20, 20)
    assert tuple(variants["hyper_id"].agent_descriptors.shape) == (20, 20)
    assert float(variants["no_role"].agent_descriptors.abs().max()) == 0.0
    assert sum(p.numel() for p in variants["mchsa"].role_hyper.parameters()) == \
        sum(p.numel() for p in variants["hyper_id"].role_hyper.parameters())
    assert isinstance(variants["joint_independent"].agent_mu, torch.nn.ModuleList)
    assert len(variants["joint_independent"].agent_mu) == 20
    assert len(variants["limb_shared"].agent_mu) == 3
    # The extra heads really add capacity for the independent baseline.
    assert sum(p.numel() for p in variants["joint_independent"].parameters()) > shared_params
    assert sum(p.numel() for p in variants["limb_shared"].parameters()) > shared_params

    # PJE action masks and gate (pure CPU tests; no Webots).
    assert [int(active_action_mask(s).sum()) for s in range(4)] == [6, 12, 16, 20]
    assert stage_for_episode(0) == 0 and stage_for_episode(500) == 1
    gate = PjeProgressGate(window=4, min_successes=99,
                           min_distance_mean=0.08, patience=2)
    for _ in range(4):
        gate.record(False, 0.05)
    assert gate.should_advance() is False  # first qualifying episode (streak 1)
    gate.record(False, 0.05)
    assert gate.should_advance() is True
    gate.reset_window()
    gate2 = PjeProgressGate(window=4, min_successes=99,
                            min_distance_mean=0.08, patience=2)
    for _ in range(8):
        gate2.record(False, 0.10)
    assert gate2.should_advance() is False
    # The 2026-12-26 pilot's absolute 0.08 threshold was unreachable. The
    # corrected gate must also trigger on relative progress from its anchor.
    gate_rel = PjeProgressGate(window=1, min_successes=99,
                               min_distance_mean=0.0, patience=2,
                               min_distance_improvement=0.002)
    gate_rel.record(False, 0.10)
    assert gate_rel.should_advance() is False  # anchor, no progress yet
    gate_rel.record(False, 0.097)
    assert gate_rel.should_advance() is False  # streak 1
    gate_rel.record(False, 0.097)
    assert gate_rel.should_advance() is True   # relative progress patience met
    print("PASS CIS_innovation_actor_variants")


def test_pje_masked_ppo_logp_parity():
    """PJE masks must zero dormant actions and exclude them from old/new logp."""
    from python_scripts.PPO.PPO_PPOnet_attention4_1 import PPO as PPOBase
    from python_scripts.PPO.PPO_PPOnet_multiagent20 import ActorCritic
    from python_scripts.PPO.pje_utils import active_action_mask

    torch.manual_seed(13)
    m = ActorCritic(20).eval()
    ppo = PPOBase(m, 20, lr=1e-4, update_epochs=1, minibatch_size=2,
                  entropy_coef=0.0, device="cpu")
    mask = active_action_mask(0).to("cpu")
    rng = np.random.RandomState(13)
    # Give the shared mean a nonzero value so masking is actually exercised.
    with torch.no_grad():
        m.agent_mu.weight.normal_(0, 0.1)
        ppo.policy_old.load_state_dict(m.state_dict())
    for t in range(2):
        im = rng.rand(128, 128).astype(np.float32)
        st = (rng.rand(20) * 2 - 1).tolist()
        action, logp, value_i = ppo.choose_action(im, st, deterministic=False,
                                                  action_mask=mask)
        action = np.asarray(action).reshape(-1)
        assert np.all(action[6:] == 0.0), action
        ppo.store_transition_catch(im, st, action, logp, reward=0.1 * t,
                                   value=value_i, done=(t == 1),
                                   episode_id=1, timestep=t, action_mask=mask)
    ppo.finish_path(last_value=0.0)
    stats = ppo.learn()
    assert stats.get("first_logp_gap") is not None and stats["first_logp_gap"] < 1e-4
    print("PASS pje_masked_ppo_logp_parity gap=%.2e" % stats["first_logp_gap"])


if __name__ == "__main__":
    test_topology_and_main()
    test_entry_has_no_local_os_shadowing()
    test_tokens_and_attention_non_degenerate()
    test_online_sequence_and_causality()
    test_ppo_replay_logp_parity()
    test_single_agent_joint_action_ppo()
    test_shared_20agent_policy()
    test_safe_20joint_target_mapping()
    test_failure_penalty_is_monotone_with_attempt_length()
    test_cis_innovation_actor_variants()
    test_pje_masked_ppo_logp_parity()
    print("ALL CIS REPAIR TESTS PASSED")
