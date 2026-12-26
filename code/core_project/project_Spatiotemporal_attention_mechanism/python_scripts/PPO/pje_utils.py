"""Progressive Joint-Agent Expansion bookkeeping and action masks.

Only the arm agents (0..5) are active in stage 0.  The active set grows by
morphological prefix: arms -> pelvis/upper legs -> lower legs/ankles ->
feet/neck/head.  The action vector stays 20-D throughout; inactive agents
are fixed to exactly zero and do not contribute a log-probability.
"""
import os
from collections import deque

import torch

NUM_AGENTS = 20
PJE_STAGE_LIMITS = (6, 12, 16, 20)
PJE_STAGE_LABELS = ("arms", "pelvis+upper-legs", "lower-legs+ankles", "all")


def stage_for_episode(episode_index):
    """Fixed stage schedule for the pje_fixed ablation.

    The default is 500 valid episodes per stage; test/pilot protocol can set
    PJE_FIXED_STAGE_EPISODES explicitly before starting a run.
    """
    per_stage = int(os.environ.get("PJE_FIXED_STAGE_EPISODES", "500"))
    return min(len(PJE_STAGE_LIMITS) - 1, max(0, int(episode_index) // max(1, per_stage)))


def active_action_mask(stage, device=None):
    """Float mask [20] with 1 for active agents and 0 for dormant agents."""
    s = min(max(int(stage), 0), len(PJE_STAGE_LIMITS) - 1)
    n = PJE_STAGE_LIMITS[s]
    m = torch.zeros(NUM_AGENTS, dtype=torch.float32, device=device)
    m[:n] = 1.0
    return m


class PjeProgressGate:
    """Rolling training-progress gate; never reads the final-test results.

    The primary signal is *relative learning progress*: the recent mean
    min-distance must improve over the first full window of this stage by
    ``min_distance_improvement``.  The 2026-12-26 pje_shared pilot stayed at
    stage 0 for all 2,000 episodes because its rolling mean was 0.0934--0.0991
    and the old absolute threshold was 0.08; that threshold was unreachable
    and therefore could not test the later stages.  The success-count and
    absolute-distance criteria remain optional alternatives.  All values are
    exposed as environment variables so a pilot can set them before freezing
    the full run.
    """

    def __init__(self, window=None, min_successes=None,
                 min_distance_mean=None, patience=None,
                 min_distance_improvement=None):
        self.window = int(window if window is not None else os.environ.get("PJE_GATE_WINDOW", "100"))
        self.min_successes = int(min_successes if min_successes is not None else os.environ.get("PJE_GATE_MIN_SUCCESSES", "5"))
        self.min_distance_mean = float(min_distance_mean if min_distance_mean is not None else os.environ.get("PJE_GATE_MIN_DISTANCE_MEAN", "0.08"))
        self.min_distance_improvement = float(
            min_distance_improvement if min_distance_improvement is not None
            else os.environ.get("PJE_GATE_MIN_IMPROVEMENT", "0.002"))
        self.patience = int(patience if patience is not None else os.environ.get("PJE_GATE_PATIENCE", "2"))
        self.history = deque(maxlen=max(1, self.window))
        self.streak = 0
        self.anchor_mean = None

    def record(self, success, min_distance):
        if min_distance is not None and float(min_distance) >= 0.0:
            self.history.append((int(bool(success)), float(min_distance)))
        else:
            self.history.append((int(bool(success)), None))

    def should_advance(self):
        if len(self.history) < self.window:
            return False
        successes = sum(h[0] for h in self.history)
        distances = [h[1] for h in self.history if h[1] is not None]
        mean_d = sum(distances) / len(distances) if distances else float("inf")
        # Anchor at the first full window of each stage.  A later stage must
        # show improvement relative to this stage's own starting behaviour,
        # not to an arbitrary absolute distance.
        if self.anchor_mean is None:
            self.anchor_mean = mean_d
        relative_progress = (self.anchor_mean - mean_d) >= self.min_distance_improvement
        cond = ((successes >= self.min_successes) or
                (mean_d <= self.min_distance_mean) or relative_progress)
        self.streak = self.streak + 1 if cond else 0
        return self.streak >= self.patience

    def reset_window(self):
        # Keep the window after unlocking? The next stage starts a fresh
        # progress window; no statistics from the previous stage are reused.
        self.history.clear()
        self.streak = 0
        self.anchor_mean = None
