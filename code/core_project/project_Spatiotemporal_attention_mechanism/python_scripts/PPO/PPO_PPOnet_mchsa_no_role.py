"""C1 ablation: morphology-conditioned actor with zeroed role descriptor."""
from python_scripts.PPO.PPO_PPOnet_mchsa import NoRoleActorCritic
from python_scripts.PPO.PPO_PPOnet_attention4_1 import PPO

ActorCritic = NoRoleActorCritic
