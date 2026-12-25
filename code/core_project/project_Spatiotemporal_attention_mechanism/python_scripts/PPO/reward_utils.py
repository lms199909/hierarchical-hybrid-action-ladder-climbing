"""Pure reward helpers for the full-body ladder-climbing controller.

The 2026-12-25 paused run showed a return/episode-length correlation of
about -0.95 after the earlier failure-penalty change: shorter failures still
returned less negative values.  The residual cause was the step-weighted
time penalty ``-0.05 * steps`` plus an equal late-failure penalty for all
steps >= 6.  The helpers here make the intended ordering explicit:
a failure after fewer decisions is always strictly worse than a failure
after more decisions.
"""

TRAIN_MAX_STEPS = 19
FAILURE_BASE_PENALTY = 3.0
FAILURE_UNUSED_STEP_PENALTY = 0.25
STEP_TIME_COST = 0.01


def failure_penalty(steps, max_steps=TRAIN_MAX_STEPS):
    """Return the negative failure penalty for a failure after ``steps``.

    The penalty magnitude is larger when the episode ends earlier:
    steps=0 -> -7.75, steps=5 -> -6.5, steps=18 -> -3.25, steps=19 -> -3.0.
    Together with the constant per-step time cost, the total failure return
    is monotonically better for longer attempts.
    """
    s = min(max(float(steps), 0.0), float(max_steps))
    return -(FAILURE_BASE_PENALTY +
             FAILURE_UNUSED_STEP_PENALTY * (float(max_steps) - s))


def time_cost_per_step():
    """Constant per-decision time cost (not multiplied by step index)."""
    return STEP_TIME_COST
