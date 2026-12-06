"""Gap G10: how much of the reported result depends on which iterate training stops at.

The recipe keeps the last iterate. If a metric fluctuates late in training (loss spikes), the final
value of each run is one draw from that fluctuation, and part of the seed-to-seed spread of the
reported numbers comes from where the spikes fall rather than from the seeds' different solutions.

For each run, a metric sampled at several late steps (the "window") is summarised by its final
value, its window median, its range, and the rank of the final value in the window. Across the
seeds of one Reynolds number, the spread of the final values is compared with the spread of the
window medians: a window median is a smoothed estimate that does not depend on the last step.

All functions take plain arrays, so they are tested on synthetic trajectories. The inputs are either
the velocity errors recorded in ``history.csv`` (every ``error_every`` steps, on every 4th node) or
metrics recomputed from model snapshots saved every ``training.checkpoint_every`` steps
(``configs/g10.yaml``).
"""

from __future__ import annotations

import numpy as np


def window(steps, values, start: int) -> tuple[np.ndarray, np.ndarray]:
    """The samples with ``step >= start``, ordered by step; the last one must be the final step."""
    steps, values = np.asarray(steps, dtype=int), np.asarray(values, dtype=float)
    order = np.argsort(steps)
    steps, values = steps[order], values[order]
    keep = steps >= start
    if keep.sum() < 2:
        raise ValueError(f"the window from step {start} holds {keep.sum()} sample(s); at least 2 are needed")
    return steps[keep], values[keep]


def trajectory_summary(steps, values, start: int, lower_is_better: bool = True) -> dict:
    """Final value against the other iterates of the window ``step >= start``."""
    s, v = window(steps, values, start)
    final = float(v[-1])
    median = float(np.median(v))
    best_i = int(np.argmin(v) if lower_is_better else np.argmax(v))
    # rank 1: the final iterate is the best of the window; rank len(v): the worst
    better = (v < final).sum().item() if lower_is_better else (v > final).sum().item()
    return {
        "window_steps": [int(x) for x in s],
        "window_values": [float(x) for x in v],
        "final": final,
        "window_median": median,
        "window_min": float(v.min()),
        "window_max": float(v.max()),
        "window_range": float(v.max() - v.min()),
        "best": float(v[best_i]),
        "best_step": int(s[best_i]),
        "final_minus_median": final - median,
        "final_relative_to_median": final / median - 1 if median != 0 else float("nan"),
        "final_rank": better + 1,
        "iterates": len(v),
    }


def _spread(x: np.ndarray) -> dict:
    return {
        "mean": float(x.mean()),
        "range": float(x.max() - x.min()),
        "std": float(x.std(ddof=1)) if len(x) > 1 else None,
    }


def seed_summary(runs: dict[str, dict]) -> dict:
    """Spread across runs (seeds) of the final values against that of the window medians and of the best iterates.

    ``final_range_over_median_range`` above 1 means the last-iterate choice widens the seed spread;
    ``mean_abs_final_minus_median`` is the typical shift of one run's number caused by stopping at the
    last iterate, in the units of the metric.
    """
    names = sorted(runs)
    final = np.array([runs[n]["final"] for n in names])
    median = np.array([runs[n]["window_median"] for n in names])
    best = np.array([runs[n]["best"] for n in names])
    shift = np.array([runs[n]["final_minus_median"] for n in names])
    f, m = _spread(final), _spread(median)
    return {
        "runs": names,
        "final": f,
        "window_median": m,
        "best_in_window": _spread(best),
        "final_range_over_median_range": f["range"] / m["range"] if m["range"] > 0 else float("inf"),
        "mean_abs_final_minus_median": float(np.mean(np.abs(shift))),
        "max_abs_final_minus_median": float(np.max(np.abs(shift))),
        "runs_whose_final_is_worst_in_window": [n for n in names if runs[n]["final_rank"] == runs[n]["iterates"]],
    }


def history_series(rows: list[dict], key: str = "velocity_rel_l2") -> tuple[list[int], list[float]]:
    """``(steps, values)`` of the rows of a ``history.csv`` in which ``key`` was recorded."""
    steps, values = [], []
    for r in rows:
        if r.get(key) not in (None, ""):
            steps.append(int(r["step"]))
            values.append(float(r[key]))
    return steps, values
