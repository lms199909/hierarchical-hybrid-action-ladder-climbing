"""Shared-parameter 20-agent policy for the CIS revision (author decision 2026-12-23).

Each of the 20 body joints is an agent.  All agents share the same encoder,
the same graph-token actor head and the same centralized value function.
Agent identity is supplied by its own joint token: the shared actor maps
[spatial joint token_j ; temporal global context] to (mu_j, sigma_j).

This module is additive: the previous two-scalar-policy PPO code remains
available in PPO_PPOnet_attention_main_cbam.py for traceability.
"""

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from python_scripts.PPO.PPO_PPOnet_attention_main_cbam import ActorCritic as _BaseAllAttentionActorCritic
from python_scripts.PPO.PPO_PPOnet_attention4_1 import PPO
from python_scripts.PPO.PPO_PPOnet_attention4_1 import (
    ImageConvEncoder, StateGraphEncoder, TemporalRNNEncoder,
)

# 20-agent exploration control (2026-12-25).
# With 20 jointly sampled scalar actions, the 10k pilot's per-agent sigma
# drifted from 0.079 to about 0.94 because the per-dimension Normal entropy
# bonus kept pushing the log-std head upward.  Keep the per-agent policy
# distribution bounded: sigma in [0.02, 0.15].  The PPO entropy coefficient
# for 20-D modes is set to zero separately.
AGENT_SIGMA_MIN = 0.02
AGENT_SIGMA_MAX = 0.15
# 2026-12-25 third diagnostic: with zero-initialized mu, zero entropy and
# sigma~0.079 the policy sat at zero action for 400+ episodes (return ~+5.07,
# std 0.07, no contact).  Start near the bounded upper sigma=0.15 instead, so
# PPO has a non-negligible stochastic gradient to leave the zero-action
# plateau.  The hard upper bound remains 0.15.
INITIAL_AGENT_LOG_STD_BIAS = -1.822  # softplus(-1.822)+1e-6 ~= 0.1499


class ActorCritic(_BaseAllAttentionActorCritic):
    """Parameter-shared 20-agent actor-critic with a centralized value head."""

    NUM_AGENTS = 20

    def __init__(self, act_dim=20):
        if int(act_dim) != self.NUM_AGENTS:
            raise ValueError('PPO_PPOnet_multiagent20 requires act_dim=20, got %r' % (act_dim,))
        # The base initializes the shared CBAM/graph/cross/time encoders.
        super().__init__(act_dim=self.NUM_AGENTS)
        # Matched-exploration override (2026-12-29 diagnostic).  Unset env
        # keeps the frozen CIS defaults [0.02,0.15], initial 0.1499.  The
        # orchestrator may set the same LADDER_SIGMA_* / LADDER_INITIAL_SIGMA
        # for both single-agent and 20-agent arms when testing the
        # architecture-vs-exploration confound.
        _smin = os.environ.get("LADDER_SIGMA_MIN")
        _smax = os.environ.get("LADDER_SIGMA_MAX")
        _sinit = os.environ.get("LADDER_INITIAL_SIGMA")
        self.sigma_min = float(_smin) if _smin not in (None, "") else AGENT_SIGMA_MIN
        self.sigma_max = float(_smax) if _smax not in (None, "") else AGENT_SIGMA_MAX
        initial_sigma = float(_sinit) if _sinit not in (None, "") else 0.15
        if not (0.0 < initial_sigma < 1.0):
            raise ValueError("LADDER_INITIAL_SIGMA must be in (0,1), got %r" % _sinit)
        self.initial_agent_log_std_bias = math.log(math.exp(initial_sigma - 1e-6) - 1.0)

        # Shared joint actor head: same weights for every joint agent.
        # Input = the agent's spatial joint token (64-d) + global temporal
        # context (64-d).
        self.agent_mu = nn.Linear(128, 1)
        # Start from the zero action (the residual controller then holds the
        # measured pose).  The paused run showed a positive shared mean drift:
        # mean shoulder actions moved 0.053 -> 0.095 while no grasp occurred.
        # Zero-init removes that arbitrary initial bias; PPO can still learn
        # a nonzero mean because the output-layer gradient is nonzero.
        nn.init.zeros_(self.agent_mu.weight)
        nn.init.zeros_(self.agent_mu.bias)
        self.agent_log_std = nn.Linear(128, 1)
        nn.init.constant_(self.agent_log_std.weight, 0.0)
        # Pilot 1 showed that an initial pre-tanh standard deviation of about
        # 0.313 is too exploratory for 20 independently perturbed joints.
        # Start narrow; PPO/entropy can still widen the distribution.
        nn.init.constant_(self.agent_log_std.bias, self.initial_agent_log_std_bias)
        # PPO.get_current_sigma() reads policy.log_std_layer.bias; point it at
        # the actual shared per-agent log-std head.
        self.log_std_layer = self.agent_log_std

    def _spatial_tokens(self, image_tokens, state_tokens):
        """Spatial token features after bidir cross-attn, one per joint [K,20,64]."""
        img_ctx, state_ctx = self.spatial_cross_attention(image_tokens, state_tokens)
        img_summary = img_ctx.mean(dim=1, keepdim=True)
        img_summary = img_summary.expand(-1, state_ctx.size(1), -1)
        return self.spatial_projector(torch.cat([img_summary, state_ctx], dim=-1))

    def _agent_heads(self, spatial_tokens, temporal_context):
        """Shared head applied identically to every agent token.

        spatial_tokens: [K,20,64]; temporal_context: [K,64]
        Returns mu, sigma: [K,20].
        """
        K, N, _ = spatial_tokens.shape
        if N != self.NUM_AGENTS:
            raise ValueError('expected 20 joint tokens, got %s' % (tuple(spatial_tokens.shape),))
        ctx = temporal_context.reshape(K, 1, -1).expand(-1, N, -1)
        agent_inputs = torch.cat([spatial_tokens, ctx], dim=-1)  # [K,20,128]
        mu = self.agent_mu(agent_inputs).squeeze(-1)             # [K,20]
        raw_log_std = self.agent_log_std(agent_inputs).squeeze(-1)
        raw_log_std = torch.clamp(raw_log_std, min=self.log_std_min * 2.0,
                                  max=self.log_std_max * 2.0)
        sigma = F.softplus(raw_log_std) + 1e-6
        mu = torch.nan_to_num(mu, nan=0.0, posinf=1e6, neginf=-1e6)
        sigma = torch.nan_to_num(sigma, nan=1e-3, posinf=1e6, neginf=-1e-6)
        sigma = torch.clamp(sigma, min=self.sigma_min, max=self.sigma_max)
        return mu, sigma

    def _central_value(self, spatial_tokens, temporal_context):
        """Centralized critic on the global state-only context.

        The critic sees the mean spatial token and the temporal global
        summary.  It does not use any action or reward information beyond the
        current history, as required for an on-policy value function.
        """
        K = spatial_tokens.size(0)
        s_summary = spatial_tokens.mean(dim=1, keepdim=True)          # [K,1,64]
        t_summary = temporal_context.reshape(K, 1, -1)                 # [K,1,64]
        final = self.final_projector(torch.cat([t_summary, s_summary], dim=-1))
        value = self.critic(final.mean(dim=1))                         # [K,1]
        return torch.nan_to_num(value, nan=0.0, posinf=1e6, neginf=-1e6)

    def forward(self, img, state):
        """Online single-step forward: mu/sigma [B,20], value [B,1]."""
        img, st_t = self._normalize_inputs(img, state)
        if img.size(0) != 1:
            raise ValueError('online forward requires batch size 1; use forward_sequence for a stored episode')
        image_global, image_tokens = self._encode_image(img)
        state_tokens = self._encode_state_tokens(st_t)
        spatial_tokens = self._spatial_tokens(image_tokens, state_tokens)  # [1,20,64]

        state_temporal_seed = self.state_temporal_projector(st_t)          # [1,1,32]
        # Same causal, stateful temporal path as the base all-attention model.
        self.update_buffer_img(image_global)
        self.update_buffer_state(state_temporal_seed)
        seq_img = self._stack_buffer(self.buffer_img)
        seq_state = self._stack_buffer(self.buffer_state)
        h_img = self.image_temporal_encoder.forward_sequence(seq_img)
        h_state = self.state_temporal_encoder.forward_sequence(seq_state)
        T = h_img.size(1)
        temporal_features = self._temporal_cross_fuse(
            h_img, h_state, self._causal_temporal_mask(T, img))            # [1,T,64]
        temporal_context = temporal_features[:, -1, :]                     # [1,64]

        mu, sigma = self._agent_heads(spatial_tokens, temporal_context)    # [1,20]
        value = self._central_value(spatial_tokens, temporal_context)       # [1,1]
        return mu, sigma, value

    def forward_sequence(self, episode_imgs, episode_states):
        """Causal episode replay for PPO: mu/sigma [T,20], value [T,1].

        No temporal deque is modified.  The same history prefix that produced
        the role-play log-probability is re-encoded with the current weights.
        """
        img, st_t = self._normalize_inputs(episode_imgs, episode_states)
        T = img.size(0)
        if T == 0 or st_t.size(0) != T:
            raise ValueError('forward_sequence expects T>0 equal lengths')
        max_hist = getattr(self.buffer_img, 'maxlen', 20)
        if T > max_hist:
            raise ValueError('episode length %d exceeds temporal window %d' % (T, max_hist))

        image_global, image_tokens = self._encode_image(img)
        state_tokens = self._encode_state_tokens(st_t)
        spatial_tokens = self._spatial_tokens(image_tokens, state_tokens)  # [T,20,64]

        state_temporal_seed = self.state_temporal_projector(st_t)          # [T,1,32]
        seq_img = image_global.reshape(1, T, -1)                           # [1,T,32]
        seq_state = state_temporal_seed.reshape(1, T, -1)
        h_img = self.image_temporal_encoder.forward_sequence(seq_img)
        h_state = self.state_temporal_encoder.forward_sequence(seq_state)
        mask = self._causal_temporal_mask(T, img)
        temporal_features = self._temporal_cross_fuse(h_img, h_state, mask)  # [1,T,64]
        temporal_context = temporal_features[0]                            # [T,64]

        mu, sigma = self._agent_heads(spatial_tokens, temporal_context)    # [T,20]
        value = self._central_value(spatial_tokens, temporal_context)       # [T,1]
        return mu, sigma, value


# ---------------------------------------------------------------------------
# 20-agent single-component ablations.  The same shared-agent head and
# centralized critic are used; only the encoder component named by the class
# changes, exactly matching the pre-specified ablation design.
# ---------------------------------------------------------------------------
class ActorCriticNoCBAM(ActorCritic):
    """20-agent variant with the CBAM image encoder removed."""
    def __init__(self, act_dim=20):
        super().__init__(act_dim)
        self.image_spatial_encoder = ImageConvEncoder(output_dim=32, dropout=0.1)


class ActorCriticNoGraphAttention(ActorCritic):
    """20-agent variant replacing SAGE/GAT state encoder by GCN only."""
    def __init__(self, act_dim=20):
        super().__init__(act_dim)
        self.state_graph_encoder = StateGraphEncoder(output_dim=32, dropout=0.1)


class ActorCriticNoTemporalAttention(ActorCritic):
    """20-agent variant replacing both temporal attention encoders by GRU."""
    def __init__(self, act_dim=20):
        super().__init__(act_dim)
        self.image_temporal_encoder = TemporalRNNEncoder(input_dim=32, hidden_dim=32)
        self.state_temporal_encoder = TemporalRNNEncoder(input_dim=32, hidden_dim=32)


class ActorCriticBase20(ActorCritic):
    """20-agent no-attention base: conv image + GCN state + GRU temporal."""
    def __init__(self, act_dim=20):
        super().__init__(act_dim)
        self.image_spatial_encoder = ImageConvEncoder(output_dim=32, dropout=0.1)
        self.state_graph_encoder = StateGraphEncoder(output_dim=32, dropout=0.1)
        self.image_temporal_encoder = TemporalRNNEncoder(input_dim=32, hidden_dim=32)
        self.state_temporal_encoder = TemporalRNNEncoder(input_dim=32, hidden_dim=32)
