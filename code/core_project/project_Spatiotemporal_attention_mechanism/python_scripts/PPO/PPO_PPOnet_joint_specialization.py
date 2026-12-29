"""Independent-joint and limb-shared actor baselines (CIS plan B2/B3).

The observations, graph/temporal encoders and centralized critic are the
same as in the shared 20-agent baseline.  Only the number of actor heads
changes: one MLP per joint (B2) or one MLP per limb group (B3).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from python_scripts.PPO.PPO_PPOnet_multiagent20 import (
    ActorCritic as SharedActorCritic20,
    AGENT_SIGMA_MIN, AGENT_SIGMA_MAX, INITIAL_AGENT_LOG_STD_BIAS,
)
from python_scripts.PPO.joint_descriptors import LIMB_GROUP_IDS


def _make_head(initial_log_std_bias=INITIAL_AGENT_LOG_STD_BIAS):
    """A small independent actor/log-std head, output initially zero."""
    mu = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
    logstd = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
    nn.init.zeros_(mu[-1].weight)
    nn.init.zeros_(mu[-1].bias)
    nn.init.zeros_(logstd[-1].weight)
    nn.init.constant_(logstd[-1].bias, initial_log_std_bias)
    return mu, logstd


class _MultiHeadActorCritic(SharedActorCritic20):
    """Shared encoder, multiple actor heads, centralized critic."""

    def _install_heads(self, heads_mu, heads_logstd, selector):
        # The base shared heads are fully replaced; they must not remain in
        # the parameter count or get gradients.
        self.agent_mu = nn.ModuleList(heads_mu)
        self.agent_log_std = nn.ModuleList(heads_logstd)
        self.register_buffer("head_selector", torch.as_tensor(selector, dtype=torch.long))
        self._selector_list = [int(x) for x in selector]
        # PPO.get_current_sigma() reads this attribute before the first
        # learning update; expose the first head (actual sigma diagnostics
        # are computed over all agents in PPO.learn).
        self.log_std_layer = self.agent_log_std[0]

    def _agent_heads(self, spatial_tokens, temporal_context):
        K, N, _ = spatial_tokens.shape
        if N != self.NUM_AGENTS:
            raise ValueError('expected 20 joint tokens, got %s' % (tuple(spatial_tokens.shape),))
        ctx = temporal_context.reshape(K, 1, -1).expand(-1, N, -1)
        agent_inputs = torch.cat([spatial_tokens, ctx], dim=-1)
        mus, sigmas = [], []
        for i in range(N):
            h = agent_inputs[:, i, :]
            g = self._selector_list[i]
            mus.append(self.agent_mu[g](h).squeeze(-1))
            raw = torch.clamp(self.agent_log_std[g](h).squeeze(-1),
                              min=self.log_std_min * 2.0,
                              max=self.log_std_max * 2.0)
            sigmas.append(torch.clamp(F.softplus(raw) + 1e-6,
                                      min=self.sigma_min, max=self.sigma_max))
        mu = torch.nan_to_num(torch.stack(mus, dim=1), nan=0.0, posinf=1e6, neginf=-1e6)
        sigma = torch.nan_to_num(torch.stack(sigmas, dim=1), nan=1e-3, posinf=1e6, neginf=-1e-6)
        return mu, sigma


class IndependentJointActorCritic(_MultiHeadActorCritic):
    """B2: each of the 20 joint agents owns a separate actor head."""

    def __init__(self, act_dim=20):
        super().__init__(act_dim=act_dim)
        heads = [_make_head(self.initial_agent_log_std_bias) for _ in range(self.NUM_AGENTS)]
        self._install_heads([h[0] for h in heads], [h[1] for h in heads],
                            list(range(self.NUM_AGENTS)))


class LimbSharedActorCritic(_MultiHeadActorCritic):
    """B3: arms share a head, legs/pelvis share a head, neck/head a third."""

    NUM_GROUPS = 3

    def __init__(self, act_dim=20):
        super().__init__(act_dim=act_dim)
        heads = [_make_head(self.initial_agent_log_std_bias) for _ in range(self.NUM_GROUPS)]
        self._install_heads([h[0] for h in heads], [h[1] for h in heads],
                            LIMB_GROUP_IDS)
