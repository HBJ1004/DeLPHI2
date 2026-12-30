"""Fourier screen using the joint Bayesian information criterion (BIC)."""

import math
from dataclasses import dataclass

import numpy as np

from .. import search
from . import load_budgets

FLOORS = {"rich": 2., "thin": 2.}
CONFIG = {"orders": [2, 3, 4, 6], "resolution": 1, "ceiling_hours": 360., "hours_per_group_day": 12.}


def curves_from(payload):
    curves = []
    for epoch in payload["epochs"]:
        rows = epoch["observations"]
        t = np.asarray([r["time_jd"] for r in rows])
        b = np.asarray([r["relative_brightness"] for r in rows])
        if not len(t):
            continue
        if not np.isfinite(t).all() or not np.isfinite(b).all() or np.any(b <= 0):
            raise ValueError("nonfinite times or nonpositive brightness")
        order = np.argsort(t)
        curves.append(search.Curve(t[order], -2.5 * np.log10(b[order])))
    return curves


def group_bounds(group, regime):
    span = max(c.time[-1] for c in group) - min(c.time[0] for c in group)
    return [FLOORS[regime], min(CONFIG["ceiling_hours"], CONFIG["hours_per_group_day"] * span)]


def _grid(group, bounds):
    span = max(c.time[-1] for c in group) - min(c.time[0] for c in group)
    step = min(.01, 1 / (5 * max(CONFIG["orders"]) * span)) / CONFIG["resolution"]
    lo, hi = 24 / bounds[1], 24 / bounds[0]
    frequencies = np.linspace(lo, hi, max(2, int(np.ceil((hi - lo) / step)) + 1))
    return frequencies, float(frequencies[1] - frequencies[0])


def screen_groups(payload, regime):
    curves = curves_from(payload)
    groups = search.observing_groups(curves) or search.sparse_observing_groups(curves)
    groups = [g for g in groups if group_bounds(g, regime)[1] > FLOORS[regime]]
    if groups and max(np.ptp(c.magnitude) for g in groups for c in g) < 1e-10:
        return []
    return groups


def cell_ranks(scores):
    """Smallest cell budget that includes each score, keeping ties together."""
    return np.searchsorted(np.sort(scores), scores, side="right").astype(np.min_scalar_type(len(scores)))


def screen_arrays(payload, regime):
    grid, bic, span = np.empty(0), np.empty(0), np.empty(0)
    if payload is not None:
        dates = [r["time_jd"] for e in payload["epochs"] for r in e["observations"]]
        if not dates or not np.isfinite(dates).all():
            raise ValueError("Invalid retained observation times")
        bounds = np.array([min(dates), max(dates)])
        if bounds[1] > bounds[0]:
            span = bounds
        groups = screen_groups(payload, regime)
        if groups:
            longest = max(groups, key=lambda g: max(c.time[-1] for c in g) - min(c.time[0] for c in g))
            grid = _grid(longest, group_bounds(longest, regime))[0]
            bic = search.profile(groups, grid, CONFIG["orders"])[0]
            if not np.isfinite(bic).all():
                raise ValueError("Nonfinite joint BIC")
    return dict(grid=grid, bic=bic, ranks=cell_ranks(bic), span=span,
                endpoints=grid[[0, -1]] if len(grid) else grid, parity=False)


@dataclass(frozen=True)
class TrialGrid:
    jd_min: float
    jd_max: float
    start_frequency_per_hour: float = 1 / 2
    end_frequency_per_hour: float = 1 / 100

    def __post_init__(self):
        if not (math.isfinite(self.jd_min) and math.isfinite(self.jd_max)
                and self.jd_max > self.jd_min):
            raise ValueError("observation span must be finite and positive")
        if not (math.isfinite(self.start_frequency_per_hour)
                and math.isfinite(self.end_frequency_per_hour)
                and self.start_frequency_per_hour >= self.end_frequency_per_hour > 0):
            raise ValueError("grid frequencies must be finite, positive, and descending")

    @property
    def step(self) -> float:
        # Preserve the C expression's evaluation order.
        return 0.5 / (self.jd_max - self.jd_min) / 24 * 0.8

    @property
    def count(self) -> int:
        return int((self.start_frequency_per_hour - self.end_frequency_per_hour) / self.step) + 1


def fine_grid(span):
    return TrialGrid(*span, end_frequency_per_hour=1 / 10000) if len(span) else None


def kept_trials(screen, regime):
    """Return fine trial indices. Keep all trials outside the coarse screen."""
    fine = fine_grid(screen["span"])
    if fine is None:
        return np.empty(0, dtype=np.int32)
    trial_frequencies = 24 * (fine.start_frequency_per_hour - np.arange(fine.count) * fine.step)
    screen_grid, ranks = screen["grid"], screen["ranks"]
    budget_percent = load_budgets()[regime]
    if not len(screen_grid):
        return np.arange(len(trial_frequencies), dtype=np.int32)
    keep = ranks <= math.floor(len(ranks) * budget_percent / 100)
    mids = (screen_grid[1:] + screen_grid[:-1]) / 2
    outside = (trial_frequencies < screen_grid[0]) | (trial_frequencies > screen_grid[-1])
    return np.flatnonzero(outside | keep[np.searchsorted(mids, trial_frequencies, side="right")]).astype(np.int32)
