"""Main CBAM-containing network chosen on 2026-12-23.

The previous active module was ``PPO_PPOnet_attention2_1`` whose image spatial
branch was a plain convolution (no CBAM).  This module is the all-attention
variant: image spatial attention uses CBAM; state spatial attention uses
SAGEConv+GATConv; both temporal branches use causal-prefix multi-head
self-attention.  It keeps the 4_1 forward, so spatial and temporal
cross-attention are active.  Final spatial/temporal summaries are concatenated
(the extra final cross-attention of AttentionFusionAblationActorCriticBase is
not part of this main variant).
"""

from python_scripts.PPO.PPO_PPOnet_attention4_1 import PPO
from python_scripts.PPO.PPO_PPOnet_attention_original_base import StrictFourOneVariantActorCriticBase


class ActorCritic(StrictFourOneVariantActorCriticBase):
    image_spatial_mode = "attention"       # CBAM in ImageSpatialAttentionEncoder
    state_spatial_mode = "attention"       # SAGEConv + GATConv
    image_temporal_mode = "attention"      # MultiHeadSelfAttention over history
    state_temporal_mode = "attention"      # MultiHeadSelfAttention over history
