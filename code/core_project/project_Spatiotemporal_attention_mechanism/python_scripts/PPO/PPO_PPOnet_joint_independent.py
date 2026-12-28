"""B2 baseline: independent per-joint actor heads + centralized critic."""
from python_scripts.PPO.PPO_PPOnet_joint_specialization import IndependentJointActorCritic
from python_scripts.PPO.PPO_PPOnet_attention4_1 import PPO

ActorCritic = IndependentJointActorCritic
