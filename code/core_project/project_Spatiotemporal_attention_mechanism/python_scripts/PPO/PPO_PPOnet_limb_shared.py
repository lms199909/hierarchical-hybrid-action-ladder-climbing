"""B3 baseline: limb-group shared actor heads + centralized critic."""
from python_scripts.PPO.PPO_PPOnet_joint_specialization import LimbSharedActorCritic
from python_scripts.PPO.PPO_PPOnet_attention4_1 import PPO

ActorCritic = LimbSharedActorCritic
