"""Static morphology descriptors for the joint-level CIS experiments.

The descriptors are *physical/kinematic* attributes, not arbitrary agent
IDs.  MCHSA conditions its per-joint actor modulation on these descriptors;
the matched HyperMARL-style control uses a one-hot agent ID instead.  Both
are deterministic and are registered as buffers by the actor classes.
"""
import re

import torch

from python_scripts.Project_config import Darwin_config
from python_scripts.PPO.graph_topology import JOINT_NAMES, JOINT_MIRROR_SIGNS

NUM_JOINTS = len(JOINT_NAMES)
assert NUM_JOINTS == 20 == len(Darwin_config.limit) == len(JOINT_MIRROR_SIGNS)


def _role_name(name):
    # ShoulderR/ShoulderL -> Shoulder, PelvYR -> PelvY, Neck -> Neck.
    return re.sub(r"[RL]$", "", name)


ROLE_NAMES = [_role_name(n) for n in JOINT_NAMES]
ROLE_GROUPS = sorted(set(ROLE_NAMES))
ROLE_TO_INDEX = {g: i for i, g in enumerate(ROLE_GROUPS)}


def joint_role_descriptors():
    """Return [20, 20] morphology descriptors.

    Features:
      * 11 one-hot functional groups (Shoulder, ArmUpper, ..., Head);
      * normalised joint-limit centre and half-range;
      * mirror-axis sign (+1 left/neck/head, -1 right);
    """
    rows = []
    for i, name in enumerate(JOINT_NAMES):
        lo, hi = Darwin_config.limit[i]
        group = torch.zeros(len(ROLE_GROUPS), dtype=torch.float32)
        group[ROLE_TO_INDEX[ROLE_NAMES[i]]] = 1.0
        centre = 0.5 * (float(lo) + float(hi)) / 3.141592653589793
        half_range = 0.5 * (float(hi) - float(lo)) / 3.141592653589793
        sign = float(JOINT_MIRROR_SIGNS[i])
        rows.append(torch.cat([
            group,
            torch.tensor([centre, half_range, sign], dtype=torch.float32),
            # Pad to 20 so the hypernetwork input width (and its parameter
            # count) exactly matches the one-hot-ID control.
            torch.zeros(NUM_JOINTS - len(ROLE_GROUPS) - 3, dtype=torch.float32),
        ]))
    return torch.stack(rows, dim=0)


def agent_id_descriptors():
    """One-hot agent IDs for the matched generic-hypernetwork control."""
    return torch.eye(NUM_JOINTS, dtype=torch.float32)


def zero_role_descriptors():
    """Ablation: no physical descriptor (same input width, all zeros)."""
    return torch.zeros(NUM_JOINTS, joint_role_descriptors().shape[1], dtype=torch.float32)


# Limb-group sharing for the MASH-style baseline.  The two arms share one
# actor head, the two legs (including pelvis) share another, and neck/head a
# third.  Exact grouping is deliberately fixed before runs.
LIMB_GROUP_IDS = [0] * 6 + [1] * 12 + [2] * 2
assert len(LIMB_GROUP_IDS) == NUM_JOINTS
