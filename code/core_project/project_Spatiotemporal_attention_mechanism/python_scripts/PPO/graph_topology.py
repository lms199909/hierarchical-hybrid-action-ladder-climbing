"""Full-body 20-joint topology for the ROBOTIS OP2 robot (excluding the two grippers).

The ordering follows ``Darwin.motorName[:20]`` in ``Webots_interfaces.py``:
ShoulderR, ShoulderL, ArmUpperR, ArmUpperL, ArmLowerR, ArmLowerL,
PelvYR, PelvYL, PelvR, PelvL, LegUpperR, LegUpperL, LegLowerR, LegLowerL,
AnkleR, AnkleL, FootR, FootL, Neck, Head.

Serial parent-child links were read from the Webots R2021a ``Darwin-op.proto``
(the ``HingeJoint`` nesting).  The robot has no actuated torso joint, so the
five limb/head-chain roots are coupled as a torso-level clique; this keeps the
graph exactly 20 joint nodes (no extra virtual node) while making it connected.

This module is deliberately data-only so the topology can be reviewed and
changed independently of the network code.
"""

JOINT_NAMES = [
    "ShoulderR", "ShoulderL", "ArmUpperR", "ArmUpperL", "ArmLowerR", "ArmLowerL",
    "PelvYR", "PelvYL", "PelvR", "PelvL", "LegUpperR", "LegUpperL",
    "LegLowerR", "LegLowerL", "AnkleR", "AnkleL", "FootR", "FootL",
    "Neck", "Head",
]
JOINT_INDEX = {name: i for i, name in enumerate(JOINT_NAMES)}

# The left/right servo axes in the Webots Darwin-op model are mirror images.
# A mirror-symmetric posture therefore requires opposite numeric increments
# for the paired joints.  The sign is the right-side (-1) / left-side (+1)
# convention already used by the old arm controller (left = state + action,
# right = state - action).  The Neck and Head are not a left/right pair.
JOINT_MIRROR_SIGNS = [
    -1, +1, -1, +1, -1, +1,       # shoulders / elbows
    -1, +1, -1, +1,               # pelvis yaw / roll
    -1, +1, -1, +1,               # upper / lower legs
    -1, +1, -1, +1,               # ankles / feet
    +1, +1,                       # neck / head
]
assert len(JOINT_MIRROR_SIGNS) == len(JOINT_NAMES) == 20

# Undirected parent-child physical links from the Darwin-op.proto hinge nesting.
SERIAL_EDGES = [
    ("Neck", "Head"),
    ("ShoulderL", "ArmUpperL"), ("ArmUpperL", "ArmLowerL"),
    ("ShoulderR", "ArmUpperR"), ("ArmUpperR", "ArmLowerR"),
    ("PelvYL", "PelvL"), ("PelvL", "LegUpperL"),
    ("LegUpperL", "LegLowerL"), ("LegLowerL", "AnkleL"), ("AnkleL", "FootL"),
    ("PelvYR", "PelvR"), ("PelvR", "LegUpperR"),
    ("LegUpperR", "LegLowerR"), ("LegLowerR", "AnkleR"), ("AnkleR", "FootR"),
]

# The five kinematically independent chains all attach to the rigid torso.
# Without an actuated torso joint, represent that shared attachment as a clique.
TORSO_ROOTS = ["Neck", "ShoulderL", "ShoulderR", "PelvYL", "PelvYR"]
TORSO_EDGES = [(TORSO_ROOTS[i], TORSO_ROOTS[j])
               for i in range(len(TORSO_ROOTS))
               for j in range(i + 1, len(TORSO_ROOTS))]

# Complete, deduplicated undirected edge list.
EDGE_PAIRS = []
_seen = set()
for _a, _b in SERIAL_EDGES + TORSO_EDGES:
    _key = tuple(sorted((JOINT_INDEX[_a], JOINT_INDEX[_b])))
    if _key not in _seen:
        _seen.add(_key)
        EDGE_PAIRS.append(_key)
EDGE_PAIRS = [(a, b) for a, b in EDGE_PAIRS if a != b]


def full_body_edge_index(device=None):
    """Return a symmetric PyG edge_index [2, E] for the 20-joint full-body graph."""
    import torch

    directed = []
    for a, b in EDGE_PAIRS:
        directed.append((a, b))
        directed.append((b, a))
    edge_index = torch.tensor(directed, dtype=torch.long).t().contiguous()
    if device is not None:
        edge_index = edge_index.to(device)
    return edge_index


def validate_topology():
    """Small self-check used by the code-audit; raises AssertionError on drift."""
    n = len(JOINT_NAMES)
    assert n == 20
    assert len(set(JOINT_NAMES)) == n
    assert len(EDGE_PAIRS) == 25, len(EDGE_PAIRS)
    # connectivity
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in EDGE_PAIRS:
        ra, rb = find(a), find(b)
        parent[ra] = rb
    assert len({find(i) for i in range(n)}) == 1
    return {"num_nodes": n, "num_undirected_edges": len(EDGE_PAIRS),
            "num_directed_edges": 2 * len(EDGE_PAIRS),
            "serial_edges": len(SERIAL_EDGES), "torso_clique_edges": len(TORSO_EDGES)}
