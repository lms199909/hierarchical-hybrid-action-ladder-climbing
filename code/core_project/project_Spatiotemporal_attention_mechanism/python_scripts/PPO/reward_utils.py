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
FAILURE_BASE_PENALTY = 6.0
FAILURE_UNUSED_STEP_PENALTY = 0.25
STEP_TIME_COST = 0.01


def failure_penalty(steps, max_steps=TRAIN_MAX_STEPS):
    """Return the negative failure penalty for a failure after ``steps``.

    The penalty magnitude is larger when the episode ends earlier:
    steps=0 -> -10.75, steps=5 -> -9.5, steps=18 -> -6.25, steps=19 -> -6.0.
    The base was raised from 3 to 6 on 2026-12-25 because the no-op policy
    (min_distance ~0.10, return ~+5.07) could finish by the horizon with no
    grasp and no failure penalty.  The combined failure return is still
    monotonically better for longer attempts.
    """
    s = min(max(float(steps), 0.0), float(max_steps))
    return -(FAILURE_BASE_PENALTY +
             FAILURE_UNUSED_STEP_PENALTY * (float(max_steps) - s))


def time_cost_per_step():
    """Constant per-decision time cost (not multiplied by step index)."""
    return STEP_TIME_COST


def failure_should_be_penalized(done, success_flag, steps, max_steps=TRAIN_MAX_STEPS):
    """Return True when a terminal step is a failure, including timeout.

    The paused 2026-12-25 run ended at the 19-decision cap without contact.
    ``done`` was not necessarily set by the environment in that case, so the
    old ``done == 1 and success_flag != 1`` branch missed the timeout and
    returned a positive shaping reward (~+5.07) for doing nothing.
    """
    return bool((not bool(success_flag)) and
                (bool(done) or (int(steps) + 1 >= int(max_steps))))
