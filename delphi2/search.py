"""Paper II Fourier and phase-dispersion search on separate survey series."""

import math
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks

# Keep the original method label for matching saved searches. Fourier runs on CPU.
METHODS = ("fourier_gpu", "pdm")
PERIOD_MIN_HOURS, PERIOD_MAX_HOURS, MERGE_RELATIVE_TOLERANCE = 2.0, 100.0, 0.01


@dataclass
class Curve:
    time: np.ndarray  # light-time corrected JD
    magnitude: np.ndarray


def observing_groups(curves):
    groups = []
    for c in sorted(curves, key=lambda c: c.time[0]):
        if not (0 < np.ptp(c.time) <= 30):
            continue
        if not groups or c.time[-1] - groups[-1][0].time[0] > 30:
            groups.append([])
        groups[-1].append(c)
    return [g for g in groups if sum(len(c.time) for c in g) >= 15]


def sparse_observing_groups(curves, window_days=30.0):
    """Build short windows from long survey lightcurves.

    Survey exports can place several years of measurements in one source
    lightcurve.  ``observing_groups`` intentionally rejects those records.
    This fallback cuts them into fixed time windows while preserving the
    source-lightcurve identity through separate magnitude offsets.  It is used
    only when the ordinary short-interval search has no usable group.
    """
    if not np.isfinite(window_days) or window_days <= 0:
        raise ValueError("window_days must be finite and positive")
    if not curves:
        return []
    origin = min(float(c.time[0]) for c in curves)
    pieces = []
    for source_index, curve in enumerate(curves):
        window_index = np.floor((curve.time - origin) / window_days).astype(int)
        for value in np.unique(window_index):
            selected = window_index == value
            if int(selected.sum()) >= 2:
                # Keep each source/window combination separate so its mean is
                # removed independently in the Fourier and PDM calculations.
                pieces.append(
                    (source_index, Curve(curve.time[selected], curve.magnitude[selected]))
                )
    grouped = {}
    for source_index, curve in pieces:
        key = int(np.floor((float(curve.time[0]) - origin) / window_days))
        grouped.setdefault(key, []).append((source_index, curve))
    return [
        [curve for _, curve in sorted(group, key=lambda item: item[0])]
        for _, group in sorted(grouped.items())
        if sum(len(curve.time) for _, curve in group) >= 15
    ]


def grid(group, harmonics=6, resolution=1):
    span = max(c.time[-1] for c in group) - min(c.time[0] for c in group)
    step = min(0.01, 1 / (5 * harmonics * span)) / resolution
    freq = np.linspace(0.12, 12.0, int(np.ceil(11.88 / step)) + 1)
    return freq, float(freq[1] - freq[0])


def _arrays(group, h):
    origin = min(c.time[0] for c in group)
    t = np.concatenate([c.time - origin for c in group])
    y = np.concatenate([c.magnitude - c.magnitude.mean() for c in group])
    lengths = [len(c.time) for c in group]
    h = min(h, max(1, (len(t) - len(group) - 2) // 2))
    return t, y, lengths, h


def fourier_rss(group, frequencies, h=4):
    """Profile out an independent offset for each original lightcurve."""
    t, y, lengths, h = _arrays(group, h)
    frequencies = np.asarray(frequencies, float)
    values = []
    for start in range(0, len(frequencies), 64):
        f = frequencies[start : start + 64]
        phase = (
            2 * np.pi * f[:, None, None] * t[None, :, None] * np.arange(1, h + 1)[None, None, :]
        )
        x = np.concatenate((np.sin(phase), np.cos(phase)), axis=2)
        left = 0
        for n in lengths:
            x[:, left : left + n] -= x[:, left : left + n].mean(axis=1, keepdims=True)
            left += n
        gram = x.transpose(0, 2, 1) @ x
        scale = np.maximum(np.trace(gram, axis1=1, axis2=2), 1.0)
        gram += (1e-10 * scale)[:, None, None] * np.eye(2 * h)
        rhs = x.transpose(0, 2, 1) @ y
        beta = np.linalg.solve(gram, rhs[..., None])[..., 0]
        rss = np.sum((y[None, :] - (x @ beta[..., None])[..., 0]) ** 2, axis=1)
        values.extend(rss)
    return np.asarray(values), 2 * h + len(group)


def binned_score(group, frequencies):
    t, y, _, _ = _arrays(group, 1)
    # Independent magnitude offsets removed before a shape-free phase comparison.
    if np.ptp(y) < 1e-12:
        return np.ones(len(frequencies))
    scores = []
    for f in frequencies:
        # Two shifted binnings reduce accidental placement at bin edges.
        vals = []
        for shift in (0.0, 0.05):
            bins = np.floor(((t * f + shift) % 1) * 10).astype(int)
            count = np.bincount(bins, minlength=10)
            sums = np.bincount(bins, weights=y, minlength=10)
            rss = float(y @ y - np.sum(sums * sums / np.maximum(count, 1)))
            dof = len(y) - np.count_nonzero(count)
            vals.append(rss / max(dof, 1))
        scores.append(np.mean(vals))
    return np.asarray(scores)


def profile(groups, frequencies, orders=(2, 3, 4, 6)):
    n = sum(len(c.time) for g in groups for c in g)
    all_rss = np.zeros((len(orders), len(frequencies)))
    parameters = np.zeros(len(orders))
    for g in groups:
        t, y, lengths, hmax = _arrays(g, max(orders))
        for oi, order in enumerate(orders):
            parameters[oi] += 2 * min(order, hmax) + len(g)
        for left in range(0, len(frequencies), 64):
            f = np.asarray(frequencies[left : left + 64])
            phase = (
                2
                * np.pi
                * f[:, None, None]
                * t[None, :, None]
                * np.arange(1, hmax + 1)[None, None, :]
            )
            x = np.concatenate((np.sin(phase), np.cos(phase)), axis=2)
            pos = 0
            for size in lengths:
                x[:, pos : pos + size] -= x[:, pos : pos + size].mean(axis=1, keepdims=True)
                pos += size
            gram = x.transpose(0, 2, 1) @ x
            rhs = x.transpose(0, 2, 1) @ y
            for oi, order in enumerate(orders):
                h = min(order, hmax)
                indices = np.r_[np.arange(h), np.arange(hmax, hmax + h)]
                a = gram[:, indices][:, :, indices]
                b = rhs[:, indices]
                ridge = 1e-10 * np.maximum(np.trace(a, axis1=1, axis2=2), 1.0)
                beta = np.linalg.solve(a + ridge[:, None, None] * np.eye(2 * h), b[..., None])[
                    ..., 0
                ]
                rss = (
                    y @ y
                    - 2 * np.sum(beta * b, axis=1)
                    + np.sum(beta * (a @ beta[..., None])[..., 0], axis=1)
                )
                all_rss[oi, left : left + len(f)] += np.maximum(rss, 0)
    all_rss /= n
    scores = n * np.log(np.maximum(all_rss, 1e-30)) + parameters[:, None] * np.log(n)
    chosen = np.argmin(scores, axis=0)
    return scores[chosen, np.arange(len(frequencies))], all_rss[chosen, np.arange(len(frequencies))]


def distinct_frequencies(values, spacing):
    retained = []
    for f in sorted(set(values)):
        if not retained or f - retained[-1] > spacing:
            retained.append(f)
    return np.asarray(retained)


def refine_minimum(objective, frequency, step):
    """Expand to bracket a local minimum; a bracket edge is not a resolved peak."""
    radius = 8 * step
    for _ in range(5):
        lo, hi = max(0.12, frequency - radius), min(12.0, frequency + radius)
        fit = minimize_scalar(objective, bounds=(lo, hi), method="bounded", options={"xatol": 1e-9})
        if min(fit.x - lo, hi - fit.x) > 0.05 * (hi - lo):
            return float(fit.x), False
        radius *= 2
    return float(fit.x), True


def estimate(curves, method, resolution=1, timeout=180):
    started = time.monotonic()

    def check():
        if time.monotonic() - started > timeout:
            raise TimeoutError("photometric search budget exhausted")

    groups = observing_groups(curves)
    if not groups:
        groups = sparse_observing_groups(curves)
    if not groups or max(np.ptp(c.magnitude) for g in groups for c in g) < 1e-10:
        return []

    orders = (2, 3, 4, 6)
    candidate_freqs = []
    step = min(grid(g, resolution=resolution)[1] for g in groups)
    for g in groups:
        freq, _ = grid(g, resolution=resolution)
        search_orders = orders if method != "pdm" else (1,)
        for h in search_orders:
            check()
            if method == "pdm":
                score = binned_score(g, freq)
            else:
                score, _ = fourier_rss(g, freq, h)
            peaks = np.unique(np.r_[0, find_peaks(-score)[0], len(freq) - 1])
            selected = sorted(peaks, key=lambda i: score[i])[:8]
            for i in selected:
                for factor in (0.5, 1, 2):
                    candidate_freqs.extend([freq[i] * factor + d for d in (0, -1, 1, -2, 2)])
    fs = [float(f) for f in candidate_freqs if 0.12 <= f <= 12]
    # Only merge candidates inside one fine search cell, never by a period percentage.
    fs = distinct_frequencies(fs, step * 0.25)
    check()
    if method == "pdm":
        scores = sum(binned_score(g, fs) for g in groups) / len(groups)
    else:
        scores, _ = profile(groups, fs, orders)
    best = np.argsort(scores)[:24]
    refined = []
    for i in best:
        check()
        f = fs[i]
        if method == "pdm":
            score = float(np.mean([binned_score(g, [f])[0] for g in groups]))
        else:
            f, _ = refine_minimum(
                lambda x: float(profile(groups, [x], orders)[0][0]), f, step
            )
            bic, _ = profile(groups, [f], orders)
            score = float(bic[0])
        refined.append({"period": 24 / f, "score": score})
    candidates = []
    for c in sorted(refined, key=lambda c: (c["score"], c["period"])):
        if all(abs(24 / c["period"] - 24 / d["period"]) > step for d in candidates):
            candidates.append(c)
        if len(candidates) == 8:
            break
    return [c["period"] for c in candidates]


def _valid_period(value):
    try:
        period = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(period) or not PERIOD_MIN_HOURS <= period <= PERIOD_MAX_HOURS:
        return None
    return period


def alias_candidates(method_rows: dict) -> list[dict]:
    """Expand the top Fourier and PDM periods to P/2, P and 2P; merge within 1%."""
    raw = []
    for method in METHODS:
        ranked = method_rows[method]
        base = _valid_period(ranked[0]) if ranked else None
        if base is None:
            continue
        for factor, label in ((0.5, "P/2"), (1.0, "P"), (2.0, "2P")):
            period = _valid_period(base * factor)
            if period is not None:
                raw.append({"period_hours": period,
                            "sources": [{"method": method, "base_period_hours": base, "alias": label}]})
    merged = []
    for candidate in sorted(raw, key=lambda item: (item["period_hours"], item["sources"][0]["method"])):
        match = next((item for item in merged
                      if abs(candidate["period_hours"] / item["period_hours"] - 1) <= MERGE_RELATIVE_TOLERANCE), None)
        if match is None:
            merged.append(candidate)
        else:
            match["sources"].extend(candidate["sources"])
    return merged


def search_periods(separate: dict | None) -> list[float]:
    """Return merged trial periods in hours for predict_axes on the grouped epochs."""
    if separate is None:
        return []
    curves = []
    for epoch in separate["epochs"]:
        t = np.array([o["time_jd"] for o in epoch["observations"]])
        m = -2.5 * np.log10([o["relative_brightness"] for o in epoch["observations"]])
        order = np.argsort(t)
        curves.append(Curve(t[order], m[order]))
    rows = {}
    for method in METHODS:
        try:
            rows[method] = estimate(curves, method, timeout=180)
        except TimeoutError:
            rows[method] = []
    return [c["period_hours"] for c in alias_candidates(rows)]
