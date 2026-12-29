from collections import deque
import gc  # 移到文件顶部，避免重复导入
import random  # 用于ReplayBuffer的sample方法
import math
import numpy as np
from copy import deepcopy
from torch.utils.data import DataLoader, TensorDataset
import torch
import torch.nn as nn
import torch_geometric
from torch_geometric.data import Data
import torch.nn.functional as F
from python_scripts.Project_config import device
from python_scripts.PPO.graph_topology import full_body_edge_index
import csv
import os
class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        # 使用deque的maxlen参数，当添加新元素且超出容量时，自动移除最旧的元素
        self.buffer = deque(maxlen=capacity)
        
    def push(self, transition_dict):
        # 直接添加，deque会自动处理容量限制
        self.buffer.append(transition_dict)
        
    def sample(self, batch_size):
        if len(self.buffer) < batch_size:
            return list(self.buffer)  # 如果缓冲区数据不足，返回所有数据
        return random.sample(list(self.buffer), batch_size)
        
    def clear(self):
        self.buffer.clear()
        
    def __len__(self):
        return len(self.buffer)


# 决策层
class DecisionLayer(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=256, output_dim=1):
        super().__init__()
        # 节点级特征处理
        self.node_fc1 = nn.Linear(input_dim, hidden_dim)
        self.node_fc2 = nn.Linear(hidden_dim, hidden_dim)

        # 全局上下文处理
        self.global_attn = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)

        # 决策输出层
        self.decision_fc = nn.Linear(hidden_dim, output_dim)

        # 层归一化
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        # 激活函数
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        """x: [batch_size, num_nodes, feature_dim]"""
        # 1. 节点级特征提取
        x = self.relu(self.node_fc1(x))
        x = self.dropout(x)
        x = self.relu(self.node_fc2(x))
        x = self.norm1(x)

        # 2. 全局注意力机制（捕获节点间依赖）
        attn_out, _ = self.global_attn(x, x, x)
        x = x + attn_out  # 残差连接
        x = self.norm2(x)

        # 3. 决策输出
        logits = self.decision_fc(x)  # [batch_size, num_nodes, 1]
        logits = logits.squeeze(-1)  # [batch_size, num_nodes]

        return logits


class TokenProjector(nn.Module):
    """Project concatenated token features to a target dimension."""

    def __init__(self, input_dim, output_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class BidirectionalCrossAttentionBlock(nn.Module):
    """Decoupled bidirectional cross-attention block for feature interaction."""

    def __init__(self, dim, heads=4, dropout=0.1):
        super().__init__()
        self.a_to_b = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.b_to_a = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_a1 = nn.LayerNorm(dim)
        self.norm_b1 = nn.LayerNorm(dim)

    def forward(self, a, b, attn_mask=None):
        # attn_mask is passed to BOTH directions (e.g. a causal T x T mask).
        a_attn, _ = self.a_to_b(a, b, b, attn_mask=attn_mask)
        b_attn, _ = self.b_to_a(b, a, a, attn_mask=attn_mask)
        a = self.norm_a1(a + a_attn)
        b = self.norm_b1(b + b_attn)
        return a, b


class ImageConvEncoder(nn.Module):
    """Pure image convolution encoder for spatial features."""

    def __init__(self, output_dim=32, dropout=0.1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool2d((8, 8)),
        )
        self.flatten = nn.Flatten()
        self.head = nn.Sequential(
            nn.Linear(8 * 8 * 8, output_dim),
        )
        self.token_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.token_head = nn.Linear(8, output_dim)
        self.token_norm = nn.LayerNorm(output_dim)

    def forward(self, img):
        feat = self.features(img)
        feat = self.flatten(feat)
        feat = self.head(feat)
        feat_min = feat.min(dim=1, keepdim=True)[0]
        feat_max = feat.max(dim=1, keepdim=True)[0]
        feat = (feat - feat_min) / (feat_max - feat_min + 1e-8)
        return feat.unsqueeze(1)

    def forward_tokens(self, img):
        """Return (global [B,1,D], 4x4 image tokens [B,16,D])."""
        feat = self.features(img)                    # [B,8,8,8]
        global_feat = self.flatten(feat)
        global_feat = self.head(global_feat)
        mn = global_feat.min(dim=1, keepdim=True)[0]
        mx = global_feat.max(dim=1, keepdim=True)[0]
        global_vec = ((global_feat - mn) / (mx - mn + 1e-8)).unsqueeze(1)
        tokens = self.token_pool(feat)               # [B,8,4,4]
        tokens = tokens.flatten(2).transpose(1, 2)   # [B,16,8]
        tokens = self.token_norm(self.token_head(tokens))
        return global_vec, tokens


class StateGraphEncoder(nn.Module):
    """Graph encoder for the 20-joint full-body angle state."""

    def __init__(self, output_dim=32, dropout=0.1):
        super().__init__()
        import torch_geometric.nn as tgnn

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.conv_graph1 = tgnn.GCNConv(1, 16)
        self.fc = nn.Linear(16, output_dim)

    def forward_single(self, graph):
        x = graph.x
        edge_index = graph.edge_index
        x = self.conv_graph1(x, edge_index)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc(x)
        mn = x.min()
        mx = x.max()
        return (x - mn) / (mx - mn + 1e-8)

    def forward(self, graph_result):
        if isinstance(graph_result, list):
            batch_graph_feats = [self.forward_single(graph).unsqueeze(0) for graph in graph_result]
            return torch.cat(batch_graph_feats, dim=0)
        return self.forward_single(graph_result).unsqueeze(0)


class StateSequenceProjector(nn.Module):
    """Project raw angle state to the shared temporal token space."""

    def __init__(self, input_dim=20, output_dim=32, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x).unsqueeze(1)


class TemporalRNNEncoder(nn.Module):
    """Temporal encoder based on GRU, easy to swap for LSTM/Transformer later."""

    def __init__(self, input_dim=32, hidden_dim=32, num_layers=1, dropout=0.0):
        super().__init__()
        self.rnn = nn.GRU(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, sequence):
        output, _ = self.rnn(sequence)
        last_token = output[:, -1:, :]
        return self.norm(last_token)

    def forward_sequence(self, sequence):
        """All-time-step outputs used by the episode-replay PPO update."""
        output, _ = self.rnn(sequence)
        return self.norm(output)


class ActorCritic(nn.Module):
    def __init__(self, act_dim):
        super().__init__()
        self.device = device
        self.relu = nn.ReLU()
        self.buffer_img = deque(maxlen=20)      # each element: Tensor [1, 128]
        self.buffer_state = deque(maxlen=20)    # each element: Tensor [1, 128]
        shared_dim = 32
        fusion_dim = 64
        final_dim = 128

        # Simplified backbone:
        # (图像卷积 + 角度图GNN + 空间交叉注意力) + (图像RNN + 角度RNN + 时间交叉注意力) + PPO
        self.image_spatial_encoder = ImageConvEncoder(output_dim=shared_dim, dropout=0.1)
        self.state_graph_encoder = StateGraphEncoder(output_dim=shared_dim, dropout=0.1)
        self.state_temporal_projector = StateSequenceProjector(input_dim=20, output_dim=shared_dim, dropout=0.1)
        self.image_temporal_encoder = TemporalRNNEncoder(input_dim=shared_dim, hidden_dim=shared_dim)
        self.state_temporal_encoder = TemporalRNNEncoder(input_dim=shared_dim, hidden_dim=shared_dim)
        self.spatial_cross_attention = BidirectionalCrossAttentionBlock(dim=shared_dim, heads=4, dropout=0.1)
        self.temporal_cross_attention = BidirectionalCrossAttentionBlock(dim=shared_dim, heads=4, dropout=0.1)
        self.spatial_projector = TokenProjector(input_dim=fusion_dim, output_dim=fusion_dim, dropout=0.1)
        self.temporal_projector = TokenProjector(input_dim=fusion_dim, output_dim=fusion_dim, dropout=0.1)
        self.final_projector = TokenProjector(input_dim=final_dim, output_dim=final_dim, dropout=0.1)

        self.decision_layer = DecisionLayer(input_dim=final_dim, hidden_dim=64, output_dim=1)
        self.critic = nn.Linear(final_dim, 1)
        self.mu_layer = nn.Linear(final_dim, act_dim)
        self.log_std_layer = nn.Linear(final_dim, act_dim)
        self.log_std_min = -20
        self.log_std_max = 2

        nn.init.constant_(self.log_std_layer.weight, 0.0)
        nn.init.constant_(self.log_std_layer.bias, -1.0)
        # Optional matched-exploration override (2026-12-29 diagnostic).
        # Default None keeps the historical unbounded single-agent baseline.
        s_min = os.environ.get("LADDER_SIGMA_MIN")
        s_max = os.environ.get("LADDER_SIGMA_MAX")
        self.sigma_min = float(s_min) if s_min not in (None, "") else None
        self.sigma_max = float(s_max) if s_max not in (None, "") else None
        s_init = os.environ.get("LADDER_INITIAL_SIGMA")
        if s_init not in (None, ""):
            init = float(s_init)
            if not (0.0 < init < 1.0):
                raise ValueError("LADDER_INITIAL_SIGMA must be in (0,1), got %r" % s_init)
            raw_bias = math.log(math.exp(init - 1e-6) - 1.0)
            nn.init.constant_(self.log_std_layer.bias, raw_bias)

    def _clip_sigma_budget(self, sigma):
        """Apply optional matched sigma bounds (no-op by default)."""
        if self.sigma_min is not None:
            sigma = torch.clamp(sigma, min=self.sigma_min)
        if self.sigma_max is not None:
            sigma = torch.clamp(sigma, max=self.sigma_max)
        return sigma

    def update_buffer_img(self, feature: torch.Tensor):
        if not isinstance(feature, torch.Tensor):
            raise TypeError("update_buffer_img expects torch.Tensor")
        f = feature.detach().cpu()
        if f.dim() == 3:
            f = f.squeeze(1)
        if f.dim() == 2 and f.shape[0] == 1:
            self.buffer_img.append(f.clone())
        elif f.dim() == 2:
            for i in range(f.shape[0]):
                self.buffer_img.append(f[i:i + 1].clone())
        else:
            raise ValueError(f"Unexpected image buffer shape: {tuple(f.shape)}")

    def update_buffer_state(self, feature: torch.Tensor):
        if not isinstance(feature, torch.Tensor):
            raise TypeError("update_buffer_state expects torch.Tensor")
        f = feature.detach().cpu()
        if f.dim() == 3:
            f = f.squeeze(1)
        if f.dim() == 2 and f.shape[0] == 1:
            self.buffer_state.append(f.clone())
        elif f.dim() == 2:
            for i in range(f.shape[0]):
                self.buffer_state.append(f[i:i + 1].clone())
        else:
            raise ValueError(f"Unexpected state buffer shape: {tuple(f.shape)}")

    def reset_buffer(self):
        self.buffer_img.clear()
        self.buffer_state.clear()

    def _normalize_inputs(self, img, state):
        if isinstance(state, list) or isinstance(state, np.ndarray):
            st_t = torch.from_numpy(np.asarray(state)).float()
        elif isinstance(state, torch.Tensor):
            st_t = state.float()
        else:
            st_t = torch.tensor(state, dtype=torch.float32)
        if st_t.dim() == 1:
            st_t = st_t.unsqueeze(0)  # (1, state_dim)
        state_batch = st_t.size(0)

        # img
        if not isinstance(img, torch.Tensor):
            img = torch.from_numpy(np.asarray(img)).float()
        # Accept dims: (H,W), (C,H,W), (N,H,W), (N,C,H,W)
        if img.dim() == 2:
            img = img.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
        elif img.dim() == 3:
            c0 = img.size(0)
            if c0 == 1:
                img = img.unsqueeze(0)  # (1,1,H,W)
            elif c0 == state_batch:
                # 与 state batch 一致时优先按 (N,H,W) 处理，避免把 N=3 误判成 RGB
                img = img.unsqueeze(1)  # (N,1,H,W)
            elif c0 == 3:
                # 单张 RGB 图像
                img = img.mean(dim=0, keepdim=True).unsqueeze(0)
            else:
                # 默认按批量灰度图处理
                img = img.unsqueeze(1)  # (N,1,H,W)
        elif img.dim() == 4:
            N, C, H, W = img.shape
            if C != 1:
                img = img.mean(dim=1, keepdim=True)  # (N,1,H,W)
        else:
            raise ValueError(f"Unsupported img dims: {img.shape}")

        # move to device
        img = img.to(self.device)
        st_t = st_t.to(self.device)
        return img, st_t

    def _stack_buffer(self, buffer_deque):
        if len(buffer_deque) == 0:
            return None
        seq = torch.cat(list(buffer_deque), dim=0)  # [T, D] on CPU
        return seq.unsqueeze(0).to(self.device)     # [1, T, D]

    def _encode_temporal_sequence(self, current_feature, buffer_deque, temporal_encoder, update_fn):
        batch_size = current_feature.shape[0]
        if batch_size == 1:
            update_fn(current_feature)
            seq = self._stack_buffer(buffer_deque)
            if seq is not None:
                return temporal_encoder(seq)
        return temporal_encoder(current_feature)

    def _encode_image(self, img):
        """Return (global image feature [B,1,32], image tokens [B,K,32])."""
        enc = self.image_spatial_encoder
        if hasattr(enc, "forward_tokens"):
            out = enc.forward_tokens(img)
            if isinstance(out, (tuple, list)) and len(out) == 2:
                return out[0], out[1]
            return out, out
        global_vec = enc(img)
        return global_vec, global_vec

    def _encode_state_tokens(self, st_t):
        return self.state_graph_encoder(self.creat_graph(st_t))

    def _spatial_summary(self, image_tokens, state_tokens):
        """Cross-attend image tokens with 20 joint tokens; return [B,1,64]."""
        img_ctx, state_ctx = self.spatial_cross_attention(image_tokens, state_tokens)
        img_summary = img_ctx.mean(dim=1, keepdim=True)
        img_summary = img_summary.expand(-1, state_ctx.size(1), -1)
        spatial_tokens = self.spatial_projector(
            torch.cat([img_summary, state_ctx], dim=-1)
        )
        return spatial_tokens.mean(dim=1, keepdim=True)

    @staticmethod
    def _causal_temporal_mask(T, ref):
        if T <= 1:
            return None
        return torch.triu(torch.ones(T, T, dtype=torch.bool, device=ref.device), diagonal=1)

    def _temporal_cross_fuse(self, temporal_img, temporal_state, attn_mask=None):
        img_ctx, state_ctx = self.temporal_cross_attention(
            temporal_img, temporal_state, attn_mask=attn_mask
        )
        features = torch.cat([img_ctx, state_ctx], dim=-1)
        return self.temporal_projector(features)

    def forward(self, img, state):
        """Online single-step forward (stateful temporal deques); [B,1] heads."""
        img, st_t = self._normalize_inputs(img, state)
        image_global, image_tokens = self._encode_image(img)
        state_tokens = self._encode_state_tokens(st_t)
        spatial_summary = self._spatial_summary(image_tokens, state_tokens)

        state_temporal_seed = self.state_temporal_projector(st_t)  # [B,1,32]
        # Online path must use the same history sequence and causal fusion as
        # forward_sequence; otherwise temporal cross-attention sees only one
        # summary token online but T tokens during the PPO update.
        self.update_buffer_img(image_global)
        self.update_buffer_state(state_temporal_seed)
        seq_img = self._stack_buffer(self.buffer_img)
        seq_state = self._stack_buffer(self.buffer_state)
        temporal_img_out = self.image_temporal_encoder.forward_sequence(seq_img)
        temporal_state_out = self.state_temporal_encoder.forward_sequence(seq_state)
        T = temporal_img_out.size(1)
        temporal_features = self._temporal_cross_fuse(
            temporal_img_out, temporal_state_out, self._causal_temporal_mask(T, img)
        )
        temporal_summary = temporal_features[:, -1:, :]
        final_features = torch.cat([temporal_summary, spatial_summary], dim=-1)
        final_features = self.final_projector(final_features)

        pooled = final_features.mean(dim=1)
        mu = self.mu_layer(pooled)
        raw_log_std = torch.clamp(self.log_std_layer(pooled),
                                  min=self.log_std_min * 2, max=self.log_std_max * 2)
        sigma = F.softplus(raw_log_std) + 1e-6
        mu = torch.nan_to_num(mu, nan=0.0, posinf=1e6, neginf=-1e6)
        sigma = torch.nan_to_num(sigma, nan=1e-3, posinf=1e6, neginf=-1e-6)
        sigma = self._clip_sigma_budget(sigma)
        value = self.critic(pooled)
        value = torch.nan_to_num(value, nan=0.0, posinf=1e6, neginf=-1e6)
        return mu, sigma, value

    def forward_sequence(self, episode_imgs, episode_states):
        """Replay one whole episode with current weights; no deque mutation.

        Returns (mu, sigma, value), each [T,1]. Spatial encoders are recomputed
        for every frame; temporal self- and cross-attention are causal. This is
        the path used by PPO.learn to compute new_logp/value on the same
        history prefix that produced the behaviour log-probability.
        """
        img, st_t = self._normalize_inputs(episode_imgs, episode_states)
        T = img.size(0)
        if T == 0 or st_t.size(0) != T:
            raise ValueError(f"forward_sequence expects T>0 equal lengths, got {img.shape}/{st_t.shape}")
        max_hist = getattr(self.buffer_img, "maxlen", 20)
        if T > max_hist:
            raise ValueError(f"episode length {T} exceeds temporal window {max_hist}")

        image_global, image_tokens = self._encode_image(img)
        state_tokens = self._encode_state_tokens(st_t)
        spatial_summary = self._spatial_summary(image_tokens, state_tokens)  # [T,1,64]

        state_temporal_seed = self.state_temporal_projector(st_t)             # [T,1,32]
        seq_img = image_global.reshape(1, T, -1)
        seq_state = state_temporal_seed.reshape(1, T, -1)

        def _temporal_seq(encoder, seq):
            if hasattr(encoder, "forward_sequence"):
                return encoder.forward_sequence(seq)
            raise AttributeError(f"temporal encoder {type(encoder).__name__} lacks forward_sequence")

        h_img = _temporal_seq(self.image_temporal_encoder, seq_img)   # [1,T,32]
        h_state = _temporal_seq(self.state_temporal_encoder, seq_state)
        mask = self._causal_temporal_mask(T, img)
        temporal_features = self._temporal_cross_fuse(h_img, h_state, mask)  # [1,T,64]
        spatial_seq = spatial_summary.reshape(1, T, -1)
        final_features = self.final_projector(torch.cat([temporal_features, spatial_seq], dim=-1))
        pooled = final_features.reshape(T, final_features.size(-1))

        mu = self.mu_layer(pooled)
        raw_log_std = torch.clamp(self.log_std_layer(pooled),
                                  min=self.log_std_min * 2, max=self.log_std_max * 2)
        sigma = F.softplus(raw_log_std) + 1e-6
        mu = torch.nan_to_num(mu, nan=0.0, posinf=1e6, neginf=-1e6)
        sigma = torch.nan_to_num(sigma, nan=1e-3, posinf=1e6, neginf=-1e-6)
        sigma = self._clip_sigma_budget(sigma)
        value = self.critic(pooled)
        value = torch.nan_to_num(value, nan=0.0, posinf=1e6, neginf=-1e6)
        return mu, sigma, value

    def create_edge_index(self):
        """Return the 20-joint full-body graph's symmetric PyG edge_index.

        The 15 serial parent-child links and the torso-level root clique are
        defined in ``python_scripts/PPO/graph_topology.py`` (20 nodes, 25
        undirected edges).  The old 4-node chain 0-1-2-3 is intentionally gone.
        """
        return full_body_edge_index(device)

    def creat_x(self, x_graph):
        """Create node features: [N] -> [N,1], [B,N] -> [B,N,1].

        Keep this generic for the 20-joint state (N=20) and for the variant
        networks that still call it with a single graph.
        """
        if isinstance(x_graph, torch.Tensor):
            x_tensor = x_graph.clone().detach().to(torch.float32)
        else:
            x_tensor = torch.tensor(x_graph, dtype=torch.float32)
        if x_tensor.dim() == 1:
            return x_tensor.view(-1, 1).to(device)
        if x_tensor.dim() == 2:
            return x_tensor.unsqueeze(-1).to(device)
        if x_tensor.dim() == 3:
            return x_tensor.to(device)
        raise ValueError(f"creat_x expects 1-D/2-D/3-D state tensor, got {tuple(x_tensor.shape)}")

    def creat_graph(self, x_graph):
        """创建包含节点的图结构，支持批量和单个输入"""
        # 创建边索引
        edge_index = self.create_edge_index()
        
        # 创建节点特征
        x = self.creat_x(x_graph)
        
        # 检查是否为批量输入
        if len(x.shape) == 3:  # 批量输入形状: [batch_size, 4, 1]
            batch_size = x.shape[0]
            # 为每个样本创建图
            graphs = []
            for i in range(batch_size):
                # 创建单个图
                graph = Data(x=x[i], edge_index=edge_index)
                graph.x = graph.x.to(device)
                graphs.append(graph)
            
            # 如果使用PyG，可以返回图列表或者使用Batch.from_data_list
            # 这里返回图列表，让调用方决定如何处理
            return graphs
        else:  # 单个输入
            # 创建单个图数据
            graph = Data(x=x, edge_index=edge_index)
            # 确保在正确的设备上
            graph.x = graph.x.to(device)
            
            return graph


class PPO:
    def __init__(self, policy: torch.nn.Module, act_dim: int,
                 lr=1e-4, clip_ratio=0.2, update_epochs=10, minibatch_size=64,
                 gamma=0.99, lam=0.95, entropy_coef=0.2, value_coef=0.5,  # 增加默认entropy_coef到0.2
                 max_grad_norm=0.5, device=device):
        """
        :param policy: ActorCritic 网络（新策略），必须返回 mu, sigma, value
        :param act_dim: 动作维度（标量动作取 1）
        """
        self.device = device
        self.policy = policy.to(self.device)
        # policy_old 用于保存收集数据时的旧策略
        self.policy_old = type(policy)(act_dim).to(self.device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        self.act_dim = act_dim

        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.clip_ratio = clip_ratio
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.gamma = gamma
        self.lam = lam
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm

        # on-policy buffer (trajectory buffer). 每次 update 前会收集若干 step 的数据
        self.reset_buffer()

    def get_current_sigma(self):
        """
        Return the most recent *actual* mean sigma computed from the policy
        outputs on stored episodes.  Before the first PPO update, fall back
        to the bias-only approximation for backward compatibility.
        The old bias-only value was misleading for input-dependent log-std
        heads (e.g. the shared 20-agent actor).
        """
        actual = getattr(self, 'last_actual_sigma_mean', None)
        if actual is not None:
            return float(actual)
        with torch.no_grad():
            layer = getattr(self.policy, 'log_std_layer', None)
            if layer is None:
                return 1.0
            if hasattr(layer, 'bias') and layer.bias is not None:
                return float(F.softplus(layer.bias.data).mean().cpu().item())
            if hasattr(layer, 'weight'):
                return float(F.softplus(layer.weight.data).mean().cpu().item())
            return 1.0


    def reset_buffer(self):
        """清空 on-policy buffer（必须在 episode 开始或 update 后调用以避免跨回合污染）"""
        self.buf_obs_img = []        # list of np arrays or tensors (H,W) or (1,H,W)
        self.buf_obs_state = []
        self.buf_actions = []
        # PJE: per-transition active-agent mask.  All-ones for ordinary runs;
        # inactive agents are fixed at action=0 and excluded from logp.
        self.buf_action_masks = []
        self.buf_logp = []           # old log probs (来自 policy_old) — 存为标量张量
        self.buf_rewards = []
        self.buf_vals = []           # value estimates from policy_old at time of collection
        self.buf_dones = []
        # Episode metadata for temporal history replay during PPO.learn.
        # A transition never uses future frames; values are grouped by episode
        # and ordered by timestep (training episodes have <= 19 steps).
        self.buf_episode_ids = []
        self.buf_timesteps = []
        self.path_start_idx = 0
        # Also clear computed returns / advantages if present to keep invariants:
        # After reset, buf_ret / buf_adv must match buf_rewards length (both zero).
        if hasattr(self, 'buf_adv'):
            self.buf_adv = []
        if hasattr(self, 'buf_ret'):
            self.buf_ret = []

    # ---------- utilities for tanh-squashed gaussian ----------
    @staticmethod
    def atanh(x):
        return 0.5 * (torch.log1p(x) - torch.log1p(-x))

    def gaussian_logprob_raw(self, mu, std, raw_action):
        """计算 Normal(mu,std) 对 raw_action 的 log_prob（不含 tanh Jacobian）"""
        var = std.pow(2)
        log_scale = std.log()
        return -0.5 * (((raw_action - mu) ** 2) / var + 2 * log_scale + math.log(2 * math.pi))

    def log_prob_tanh_action(self, mu, std, action, action_mask=None):
        """
        Safe tanh-squash log-prob implementation.
        Includes:
        - nan/inf sanitization
        - stable atanh
        - stable log-Jacobian
        - clamped std
        """

        # ---------------------------------------
        # 1. Sanitize inputs (avoid NaN propagation)
        # ---------------------------------------
        mu = torch.nan_to_num(mu, nan=0.0, posinf=1e6, neginf=-1e6)
        std = torch.nan_to_num(std, nan=1e-3, posinf=1e6, neginf=1e-6)
        action = torch.nan_to_num(action, nan=0.0, posinf=0.999999, neginf=-0.999999)
        
        # clamp std for stability
        std = torch.clamp(std, 1e-6, 1e3)

        # ---------------------------------------
        # 2. Atanh (invert tanh) in a numerically stable way
        # ---------------------------------------
        # avoid atanh exploding at ±1:
        eps = 1e-6
        clipped = action.clamp(-1 + eps, 1 - eps)

        # correct definition of atanh:
        # atanh(x) = 0.5 * log((1+x)/(1-x))
        raw = 0.5 * (torch.log1p(clipped) - torch.log1p(-clipped))

        # ---------------------------------------
        # 3. Normal distribution for raw
        # ---------------------------------------
        try:
            normal = torch.distributions.Normal(mu, std)
        except Exception as e:
            print("\n[ERROR] Normal() creation failed in log_prob_tanh_action")
            print("  mu min/mean/max:", mu.min().item(), mu.mean().item(), mu.max().item())
            print("  std min/mean/max:", std.min().item(), std.mean().item(), std.max().item())
            raise

        logp_raw = normal.log_prob(raw)  # shape: [B, act_dim]

        # ---------------------------------------
        # 4. Tanh squash adjustment:
        #    logp = logp_raw - log(1 - tanh(raw)^2)
        # ---------------------------------------
        # ensure Jacobian is safe: 1 - clipped^2 ∈ (0,1)
        jacobian = 1 - clipped.pow(2) + 1e-6
        logp = logp_raw - torch.log(jacobian)

        # ---------------------------------------
        # 5. Final logp: sum over ACTIVE action dims.  For PJE the dormant
        #    agents have a fixed zero action and must not contribute a policy
        #    gradient or an importance-ratio term.
        # ---------------------------------------
        if action_mask is not None:
            mask_t = torch.as_tensor(action_mask, dtype=logp.dtype,
                                     device=logp.device)
            if mask_t.numel() == logp.numel():
                mask_t = mask_t.reshape_as(logp)
            elif mask_t.dim() == 1 and mask_t.numel() == logp.size(-1):
                mask_t = mask_t.reshape(1, -1)
            else:
                raise ValueError('action_mask shape %s incompatible with logp %s'
                                 % (tuple(mask_t.shape), tuple(logp.shape)))
            logp = logp * mask_t
        logp = logp.sum(dim=-1, keepdim=True)

        # ---------------------------------------
        # 6. Last safety layer (avoid NaN going out)
        # ---------------------------------------
        logp = torch.nan_to_num(logp, nan=0.0, posinf=-50.0, neginf=-50.0)

        return logp



    # ---------- data collection API ----------
    def choose_action(self, obs_img, obs_state, deterministic=False,
                      action_mask=None):
        """Convert input -> run policy_old -> sample/logp/value -> return numpy scalars."""
        # Keep behaviour-policy forward deterministic (no dropout / batch-size
        # dependent BatchNorm stats); PPO.learn uses the same eval-mode path.
        self.policy_old.eval()
        # convert inputs to tensors
        if isinstance(obs_img, np.ndarray):
            img_t = torch.from_numpy(obs_img)
        else:
            img_t = obs_img

        if isinstance(obs_state, np.ndarray):
            st_t = torch.from_numpy(obs_state)
        elif isinstance(obs_state, list):
            st_t = torch.tensor(obs_state, dtype=torch.float32)
        else:
            st_t = obs_state

        # ensure dims
        if img_t.dim() == 2:
            img_t = img_t.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
        elif img_t.dim() == 3:
            img_t = img_t.unsqueeze(0)               # (1,C,H,W)
        if st_t.dim() == 1:
            st_t = st_t.unsqueeze(0)

        img_t = img_t.float().to(self.device)
        st_t = st_t.float().to(self.device)

        with torch.no_grad():
            mu, sigma, value = self.policy_old(img_t, st_t)

            # sanitize outputs
            mu = torch.nan_to_num(mu, nan=0.0, posinf=1e6, neginf=-1e6)
            sigma = torch.nan_to_num(sigma, nan=1e-3, posinf=1e6, neginf=1e-6)
            sigma = torch.clamp(sigma, min=1e-6, max=1e6)

            if deterministic:
                raw = mu
            else:
                dist = torch.distributions.Normal(mu, sigma)
                raw = dist.rsample()

            mask_t = None
            if action_mask is not None:
                mask_t = torch.as_tensor(action_mask, dtype=torch.float32,
                                         device=self.device).reshape(1, -1)
                if mask_t.numel() != mu.numel():
                    raise ValueError('action_mask must have act_dim entries')
                # Dormant joint agents are fixed at zero raw/action.
                raw = raw * mask_t
            action_raw = torch.tanh(raw)  # in [-1, 1]
            action = 0.5 * action_raw      # scale to [-0.5, 0.5] for env constraints
            logp = self.log_prob_tanh_action(mu, sigma, action_raw,
                                             action_mask=mask_t)

            action_np = action.cpu().numpy().squeeze()
            logp_f = float(logp.cpu().numpy().squeeze())
            value_f = float(value.cpu().numpy().squeeze())

        return action_np, logp_f, value_f



    def store_transition_catch(self, obs_img, obs_state, action, logp, reward, value, done,
                               episode_id=None, timestep=None, action_mask=None):
        """
        存储一步交互数据到 buffer。
        """

        # ---------- obs_img ----------
        if isinstance(obs_img, np.ndarray):
            img_t = torch.from_numpy(obs_img).float()
        elif isinstance(obs_img, torch.Tensor):
            img_t = obs_img.detach().cpu().float()
        else:
            raise TypeError(f"obs_img type invalid: {type(obs_img)}")

        # ---------- obs_state ----------
        if isinstance(obs_state, list):
            st_t = torch.tensor(obs_state, dtype=torch.float32)
        elif isinstance(obs_state, np.ndarray):
            st_t = torch.from_numpy(obs_state).float()
        elif isinstance(obs_state, torch.Tensor):
            st_t = obs_state.detach().cpu().float()
        else:
            raise TypeError(f"obs_state type invalid: {type(obs_state)}")

        # ---------- action ----------
        if isinstance(action, np.ndarray):
            a_t = torch.from_numpy(action).float()
        elif isinstance(action, torch.Tensor):
            a_t = action.detach().cpu().float()
        elif isinstance(action, (float, int, np.floating, np.integer)):
            a_t = torch.tensor([float(action)], dtype=torch.float32)
        else:
            raise TypeError(f"action type invalid: {type(action)}")

        # normalize action shape to (act_dim,) or scalar (1)
        if a_t.ndim == 0:
            a_t = a_t.unsqueeze(0)

        # ---------- store ----------
        self.buf_obs_img.append(img_t.clone())
        self.buf_obs_state.append(st_t.clone())
        self.buf_actions.append(a_t.clone())
        if action_mask is None:
            mask_t = torch.ones(int(self.act_dim), dtype=torch.float32)
        else:
            mask_t = torch.as_tensor(action_mask, dtype=torch.float32).reshape(-1).cpu()
            if mask_t.numel() != int(self.act_dim):
                raise ValueError('action_mask must have act_dim entries')
        self.buf_action_masks.append(mask_t.clone())

        self.buf_logp.append(float(logp))
        self.buf_rewards.append(float(reward))
        self.buf_vals.append(float(value))
        self.buf_dones.append(bool(done))
        # Without explicit metadata (legacy callers) treat each transition as
        # its own one-step episode; PPO_episoid_1 always passes the real ids.
        if episode_id is None:
            episode_id = f'legacy_single_{len(self.buf_rewards) - 1}'
        if timestep is None:
            timestep = len(self.buf_rewards) - 1
        self.buf_episode_ids.append(episode_id)
        self.buf_timesteps.append(int(timestep))


    # ---------- finish path and GAE ----------
    def finish_path(self, last_value=0.0):
        """
        当一个 episode 结束或在中间截断要计算 returns/advantages 时调用。
        通过对当前 buffer 中从 path_start_idx 开始到末尾的段计算 GAE，并把 computed returns & advantages 存回 buffer。
        last_value: 如果不是终止（done==False），由当前策略估计的 next value；否则为 0。
        """
        path_slice = slice(self.path_start_idx, len(self.buf_rewards))
        rewards = np.array(self.buf_rewards[path_slice], dtype=np.float32)
        values = np.array(self.buf_vals[path_slice], dtype=np.float32)
        dones = np.array(self.buf_dones[path_slice], dtype=np.bool_)

        # append last_value to values for delta computation
        values_extended = np.append(values, last_value)
        
        # GAE
        advantages = np.zeros_like(rewards)
        lastgaelam = 0
        for t in reversed(range(len(rewards))):
            nonterminal = 1.0 - float(dones[t])
            delta = rewards[t] + self.gamma * values_extended[t + 1] * nonterminal - values_extended[t]
            lastgaelam = delta + self.gamma * self.lam * nonterminal * lastgaelam
            advantages[t] = lastgaelam

        returns = advantages + values

        # store as lists aligned with buffer
        # we will attach advantage & returns arrays to lists parallel to buf_rewards
        if not hasattr(self, 'buf_adv'):
            self.buf_adv = []
            self.buf_ret = []
        # extend with computed ones
        self.buf_adv.extend(advantages.tolist())
        self.buf_ret.extend(returns.tolist())

        # move path start
        self.path_start_idx = len(self.buf_rewards)
            
    # ---------- main update (PPO) ----------
    def learn(self):
        """PPO update with episode-level temporal history replay.

        Fix relative to upstream 714181ea: ``self.policy(b_imgs, b_states)``
        used the batch>1 fallback that ignored temporal history. Here the
        stored transitions are grouped by episode, and the *current* policy is
        run over each causal episode prefix via ``forward_sequence``.  The
        old_logp from rollout therefore sees exactly the same condition as
        new_logp before the first optimizer step.  Deques are not touched.
        """
        n = len(self.buf_rewards)
        if n == 0:
            return dict(loss=0.0, policy_loss=0.0, value_loss=0.0, entropy=0.0)

        assert hasattr(self, 'buf_adv') and len(self.buf_adv) == n, \
            "Must call finish_path for all trajectories before update()"

        device = self.device
        actions = torch.stack([a.float() for a in self.buf_actions]).to(device)
        action_masks = torch.stack([m.float() for m in self.buf_action_masks]).to(device)
        old_logp = torch.tensor(self.buf_logp, dtype=torch.float32, device=device)
        returns = torch.tensor(self.buf_ret, dtype=torch.float32, device=device)
        raw_advantages = torch.tensor(self.buf_adv, dtype=torch.float32, device=device)

        adv_mean = raw_advantages.mean()
        adv_std = raw_advantages.std(unbiased=False)
        advantages = (raw_advantages - adv_mean) / (adv_std + 1e-8)
        adv_scale = torch.clamp(adv_std.detach(), min=0.5, max=10.0)
        actor_advantages = advantages * adv_scale

        try:
            if (not torch.isfinite(returns).all()) or (not torch.isfinite(raw_advantages).all()) \
                    or (not torch.isfinite(actor_advantages).all()):
                print("[PPO.learn] Skipping update: returns/advantages contain NaN/Inf")
                return dict(loss=0.0, policy_loss=0.0, value_loss=0.0, entropy=0.0,
                            log_std_mean=0.0, log_std_grad_norm=0.0, mean_sigma=0.0, skipped=True)
            if returns.abs().max() > 1e5 or raw_advantages.abs().max() > 1e5 \
                    or actor_advantages.abs().max() > 1e5:
                print("[PPO.learn] Skipping update: returns/advantages too large")
                return dict(loss=0.0, policy_loss=0.0, value_loss=0.0, entropy=0.0,
                            log_std_mean=0.0, log_std_grad_norm=0.0, mean_sigma=0.0, skipped=True)
        except Exception as e:
            print("[PPO.learn] Safety check error: %s, skipping update." % e)
            return dict(loss=0.0, policy_loss=0.0, value_loss=0.0, entropy=0.0,
                        log_std_mean=0.0, log_std_grad_norm=0.0, mean_sigma=0.0, skipped=True)

        # ---- group transitions by episode, ordered by within-episode t ----
        epids = getattr(self, 'buf_episode_ids', None)
        tsteps = getattr(self, 'buf_timesteps', None)
        if epids is None or len(epids) != n:
            # legacy callers without metadata: one-step episodes, no stale mix.
            groups = {j: [j] for j in range(n)}
        else:
            groups = {}
            for j, eid in enumerate(epids):
                groups.setdefault(eid, []).append(j)
            for eid in groups:
                groups[eid].sort(key=lambda j: tsteps[j] if tsteps is not None else j)
        episodes = list(groups.values())

        # Build per-episode image/state tensors once on device.  Images are
        # stored as [1,H,W] or [H,W]; both become [T,1,H,W] for
        # _normalize_inputs.  Spatial encoders are recomputed by the current
        # policy on every epoch (not cached from the behaviour encoder).
        episode_payload = []
        for idxs in episodes:
            imgs = []
            for j in idxs:
                im = self.buf_obs_img[j].float()
                if im.dim() == 2:
                    im = im.unsqueeze(0)          # [H,W] -> [1,H,W]
                elif im.dim() == 3 and im.shape[0] == 1:
                    pass
                elif im.dim() == 3 and im.shape[0] == 3:
                    im = im.mean(dim=0, keepdim=True)
                elif im.dim() == 4 and im.shape[0] == 1:
                    im = im.squeeze(0)
                else:
                    raise ValueError("unexpected buffered image shape %s" % (tuple(im.shape),))
                imgs.append(im)
            img_t = torch.stack(imgs, dim=0).to(device)              # [T,1,H,W]
            state_t = torch.stack([self.buf_obs_state[j].float() for j in idxs], dim=0).to(device)
            if state_t.dim() != 2:
                raise ValueError("unexpected buffered state shape %s" % (tuple(state_t.shape),))
            episode_payload.append((idxs, img_t, state_t))

        from copy import deepcopy
        policy_backup = deepcopy(self.policy.state_dict())
        was_training = self.policy.training
        self.policy.eval()  # deterministic dropout+BN for old/new logp consistency

        # diagnostic exposed for the audit: mean |new-old| on the first batch
        # before any optimizer step; must be ~0 when history replay is right.
        first_logp_gap = None

        def rollback():
            self.policy.load_state_dict(policy_backup)
            self.policy_old.load_state_dict(policy_backup)
            self.policy.train(was_training)
            return dict(loss=0.0, policy_loss=0.0, value_loss=0.0, entropy=0.0,
                        log_std_mean=0.0, log_std_grad_norm=0.0, mean_sigma=0.0, skipped=True)

        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        iters = 0

        for epoch in range(self.update_epochs):
            # Whole episodes are the unit of temporal replay; never split a
            # sequence across minibatches.  Shuffle episodes each epoch and
            # pack them until ~minibatch_size transitions.
            order = list(range(len(episodes)))
            random.shuffle(order)
            batches, cur, cur_n = [], [], 0
            for ei in order:
                cur.append(ei)
                cur_n += len(episodes[ei])
                if cur_n >= self.minibatch_size:
                    batches.append(cur)
                    cur, cur_n = [], 0
            if cur:
                batches.append(cur)

            for batch_ids in batches:
                mu_list, sigma_list, value_list, idx_all = [], [], [], []
                for ei in batch_ids:
                    idxs, img_t, state_t = episode_payload[ei]
                    mu_i, sigma_i, value_i = self.policy.forward_sequence(img_t, state_t)
                    # Keep the last dimension as act_dim (1 for the two-agent
                    # runner, 2 for the single-agent baseline).
                    mu_list.append(mu_i.reshape(-1, self.act_dim))
                    sigma_list.append(sigma_i.reshape(-1, self.act_dim))
                    value_list.append(value_i.reshape(-1))
                    idx_all.extend(idxs)

                mu = torch.cat(mu_list, dim=0)
                sigma = torch.clamp(torch.cat(sigma_list, dim=0), 1e-6, 1e3)
                value_pred = torch.cat(value_list, dim=0)
                idx_t = torch.tensor(idx_all, dtype=torch.long, device=device)
                b_actions = actions[idx_t]
                b_action_masks = action_masks[idx_t]
                b_old_logp = old_logp[idx_t].reshape(-1, 1)
                b_returns = returns[idx_t]
                b_adv = actor_advantages[idx_t].reshape(-1, 1)

                if not (torch.isfinite(mu).all() and torch.isfinite(sigma).all()
                        and torch.isfinite(value_pred).all()):
                    print("[PPO.learn] non-finite policy output; rolling back")
                    return rollback()

                new_logp = self.log_prob_tanh_action(mu, sigma, b_actions * 2.0,
                                                     action_mask=b_action_masks)
                logp_gap = (new_logp - b_old_logp).abs().mean().detach()
                if first_logp_gap is None:
                    first_logp_gap = float(logp_gap.cpu().item())
                    print("[PPO.learn] pre-update |new_logp-old_logp| mean = %.8f" % first_logp_gap)

                ratio = torch.exp(new_logp - b_old_logp)
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * b_adv
                policy_loss = -torch.mean(torch.min(surr1, surr2))
                ent = torch.distributions.Normal(mu, sigma).entropy().sum(dim=-1).mean()
                value_loss = F.mse_loss(value_pred, b_returns)
                loss = policy_loss - self.entropy_coef * ent + self.value_coef * value_loss

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                try:
                    if not torch.isfinite(loss) or loss.abs().item() > 1e4:
                        print("[PPO.learn] invalid loss %.4f; rolling back" % float(loss.item()))
                        return rollback()
                    for name, param in self.policy.named_parameters():
                        if not torch.isfinite(param).all() or param.abs().max().item() > 1e5:
                            print("[PPO.learn] invalid parameter %s; rolling back" % name)
                            return rollback()
                except Exception as e:
                    print("[PPO.learn] safety check error: %s; rolling back" % e)
                    return rollback()

                total_loss += float(loss.item())
                total_policy_loss += float(policy_loss.item())
                total_value_loss += float(value_loss.item())
                total_entropy += float(ent.item())
                iters += 1

        # make the updated policy the new behaviour policy
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.policy.train(was_training)

        # Actual sigma/log-std diagnostics (2026-12-25).
        # get_current_sigma()/the old log_std_mean used only log_std_layer.bias.
        # For an input-dependent log_std head that misses the learned weights:
        # the 10k run's bias-only sigma stayed at 0.081 while the actual output
        # sigma grew to about 0.94.  Re-evaluate the final policy on the same
        # stored episode histories and summarize the real outputs instead.
        actual_sigma_mean = 0.0
        actual_sigma_min = 0.0
        actual_sigma_max = 0.0
        actual_log_std_mean = 0.0
        actual_log_std_min = 0.0
        actual_log_std_max = 0.0
        try:
            self.policy.eval()
            with torch.no_grad():
                sigma_parts = []
                for _idxs, _img_t, _state_t in episode_payload:
                    _, _sigma_i, _ = self.policy.forward_sequence(_img_t, _state_t)
                    sigma_parts.append(_sigma_i.reshape(-1, self.act_dim))
                if sigma_parts:
                    all_sigma = torch.cat(sigma_parts, dim=0).float()
                    actual_sigma_mean = float(all_sigma.mean().cpu().item())
                    actual_sigma_min = float(all_sigma.min().cpu().item())
                    actual_sigma_max = float(all_sigma.max().cpu().item())
                    # All ActorCritic variants use sigma = softplus(raw_log_std)+1e-6.
                    effective_log_std = torch.log(
                        (all_sigma - 1e-6).clamp_min(1e-8))
                    actual_log_std_mean = float(effective_log_std.mean().cpu().item())
                    actual_log_std_min = float(effective_log_std.min().cpu().item())
                    actual_log_std_max = float(effective_log_std.max().cpu().item())
        except Exception as e:
            print("[PPO.learn] actual sigma diagnostics failed: %s" % e)
        finally:
            self.policy.train(was_training)

        log_std_mean = 0.0
        log_std_grad_norm = 0.0
        mean_sigma = 0.0
        try:
            if hasattr(self.policy, 'log_std_layer'):
                with torch.no_grad():
                    # Report the real output statistics, not the bias-only proxy.
                    log_std_mean = actual_log_std_mean
                    mean_sigma = actual_sigma_mean
                grads = [p.grad.norm().cpu().item() for p in self.policy.log_std_layer.parameters() if p.grad is not None]
                if grads:
                    log_std_grad_norm = float(sum(grads))
        except Exception:
            pass

        # Keep the per-episode `sigma` logger tied to the real output mean.
        self.last_actual_sigma_mean = actual_sigma_mean

        self.reset_buffer()
        if hasattr(self, 'buf_adv'):
            try:
                del self.buf_adv
                del self.buf_ret
            except Exception:
                pass

        return dict(loss=total_loss / max(1, iters),
                    policy_loss=total_policy_loss / max(1, iters),
                    value_loss=total_value_loss / max(1, iters),
                    entropy=total_entropy / max(1, iters),
                    log_std_mean=log_std_mean,
                    log_std_grad_norm=log_std_grad_norm,
                    mean_sigma=mean_sigma,
                    actual_sigma_mean=actual_sigma_mean,
                    actual_sigma_min=actual_sigma_min,
                    actual_sigma_max=actual_sigma_max,
                    actual_log_std_mean=actual_log_std_mean,
                    actual_log_std_min=actual_log_std_min,
                    actual_log_std_max=actual_log_std_max,
                    first_logp_gap=first_logp_gap)

    def reset_temporal_buffers(self):
        """Local fix: clear feature-history deques of policy and policy_old.

        Upstream 714181ea never clears these deques. With stateful temporal
        encoders this leaks histories across episodes and also lets test-time
        observations contaminate subsequent training episodes.
        """
        self.policy.reset_buffer()
        self.policy_old.reset_buffer()

    # ---------- helper to bootstrap unfinished episode ----------
    def finish_path_with_value(self, last_img, last_state):
        """
        当你在 update 前希望对仍未结束的 episode 做 bootstrap（即不是 done），
        使用当前 policy 计算 last_value 并调用 finish_path(last_value)
        """
        # prepare tensors
        if isinstance(last_img, np.ndarray):
            img_t = torch.tensor(last_img, dtype=torch.float32, device=self.device).unsqueeze(0)
        else:
            img_t = last_img.to(self.device).unsqueeze(0).float()

        if isinstance(last_state, np.ndarray):
            st_t = torch.tensor(last_state, dtype=torch.float32, device=self.device).unsqueeze(0)
        else:
            st_t = last_state.to(self.device).unsqueeze(0).float()

        with torch.no_grad():
            _, _, last_value = self.policy_old(img_t, st_t)
            last_value = float(last_value.cpu().numpy().squeeze())
        self.finish_path(last_value=last_value)

    # ---------- convenience: call at start of data-collection to freeze old policy ----------
    def start_collection(self):
        """
        在开始新一轮数据收集前调用（把 policy 的当前参数 copy 到 policy_old）。
        典型流程：
          ppo.start_collection()
          for t in range(T): interact and store_transition(...)
          for each episode: finish_path(...)  # includes bootstrap for last incomplete traj
          ppo.update()
        """
        self.policy_old.load_state_dict(self.policy.state_dict())
