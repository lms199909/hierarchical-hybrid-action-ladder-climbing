"""Reproduce the attention-branch audit findings without Webots.

Run:  python docs/CIS_evidence/audit_attention_shapes.py
"""
import os
import sys
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
PROJECT = os.path.join(ROOT, "code", "core_project", "project_Spatiotemporal_attention_mechanism")
sys.path.insert(0, PROJECT)
os.chdir(PROJECT)

from python_scripts.PPO.PPO_PPOnet_attention import ActorCritic
from Spatiotemporal_attention_mechanism.spatial_attention.bidirectional_cross_attention import BidirectionalCrossAttention

torch.manual_seed(0)
model = ActorCritic(act_dim=1).to("cpu")
model.eval()
seen = {}
model.tem_attn1.register_forward_pre_hook(lambda mod, args: seen.__setitem__("tem_attn1_input_shape", tuple(args[0].shape)))
model.tem_attn2.register_forward_pre_hook(lambda mod, args: seen.__setitem__("tem_attn2_input_shape", tuple(args[0].shape)))
orig = model.spatial_vision_graph_attn.forward
def wrapped(x, context, *a, **kw):
    seen.setdefault("spatial_cross_shapes", []).append((tuple(x.shape), tuple(context.shape)))
    return orig(x, context, *a, **kw)
model.spatial_vision_graph_attn.forward = wrapped

img = torch.rand(1, 1, 128, 128)
state = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
with torch.no_grad():
    for _ in range(3):
        mu, sigma, value = model(img, state)

print("forward output shapes:", tuple(mu.shape), tuple(sigma.shape), tuple(value.shape))
for k, v in seen.items():
    print(k, "=", v)
print("expected temporal attention shape for a 3-step history: (1, 3, 128)")
print("observed temporal attention shape: ", seen.get("tem_attn1_input_shape"))
print("temporal_history_bytes_used_by_attention =", seen.get("tem_attn1_input_shape")[0] if isinstance(seen.get("tem_attn1_input_shape"), tuple) else "n/a")

# Reverse cross-attention: one-token image side means softmax over that side is identically 1.
torch.manual_seed(0)
cross = BidirectionalCrossAttention(dim=128, heads=4, dim_head=32, prenorm=True)
cross.eval()
x_img = torch.randn(1, 1, 128)
x_graph = torch.randn(1, 4, 128)
with torch.no_grad():
    out_img, out_graph, attn_img_answer, attn_graph_answer = cross(x_img, x_graph, return_attn=True)
print("cross attention logits/weights shapes: image<-graph", tuple(attn_img_answer.shape), "graph<-image", tuple(attn_graph_answer.shape))
print("graph<-image attention weights min/max:", attn_graph_answer.min().item(), attn_graph_answer.max().item())
print("max pairwise difference across the 4 graph-token outputs:", (out_graph[0] - out_graph[0, :1]).abs().max().item())

# Graph branch: registered topology
edges = model.create_edge_index()
print("create_edge_index shape:", tuple(edges.shape), "edges:", edges.tolist())
print("graph node count (create_edge_index): 4; observe creat_x maps each of 4 state scalars to one scalar node feature:", tuple(model.creat_x(state).shape))
