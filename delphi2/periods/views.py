"""Prepare the multi-survey (rich) and capped ZTF (thin) period-network views."""

import hashlib
from collections import defaultdict

import numpy as np

from ..prepare import _gaia_transits, _geometry, _observing_tdb, calibrate

SEED = 20261107
BANDS = ["dense", "AS_V", "ATL_c", "ATL_o", "Cat_G", "Gaia_G", "MtL_G", "PS12_w",
         "USNO_V", "ZTF_g", "ZTF_r"]


def _unit_interval(*parts: object) -> float:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _covered(rows, ephemeris):
    if ephemeris is None or "sun_vector" in rows[0]:
        return rows
    dates = _observing_tdb(rows)
    with np.errstate(invalid="ignore", divide="ignore"):
        sun, observer, r, delta, alpha, emission = ephemeris.geometry(dates, None)
    ok = (np.isfinite(sun).all(axis=1) & np.isfinite(observer).all(axis=1) & np.isfinite(r) & np.isfinite(delta)
          & np.isfinite(alpha) & np.isfinite(emission) & (r > 0) & (delta > 0))
    return [row for row, good in zip(rows, ok) if good]


def capped_ztf(rows, object_id, ephemeris=None):
    """Apply the joint ZTF cap using each row's position within its covered band."""
    bands = defaultdict(list)
    for row in rows:
        if row["survey"] in ("ZTF_r", "ZTF_g"):
            bands[row["survey"]].append(row)
    covered = {band: _covered(values, ephemeris) for band, values in bands.items()}
    cap = 150 + int(_unit_interval("s3zcap", SEED, object_id) * 451)
    ranked = sorted(
        (_unit_interval(SEED, object_id, band, repr(row["source_jd"]), position), band, position)
        for band, values in covered.items() for position, row in enumerate(values)
    )[:cap]
    keep = {(band, position) for _, band, position in ranked}
    return [row for band, values in covered.items() for position, row in enumerate(values)
            if (band, position) in keep]


def measurements(payload):
    """Both recipe-M views already use emission dates. Keep missing errors masked."""
    series = []
    for epoch in payload["epochs"]:
        rows = epoch["observations"]
        band = epoch["epoch_id"]
        t = np.array([r["time_jd"] for r in rows], dtype=float)
        mag = -2.5 * np.log10([r["relative_brightness"] for r in rows])
        sun = np.array([r["sun_asteroid_ecliptic_j2000_au"] for r in rows])
        observer = np.array([r["observer_asteroid_ecliptic_j2000_au"] for r in rows])
        delta = np.linalg.norm(observer, axis=1)
        angle = np.arccos(np.clip((sun * observer).sum(1) / (np.linalg.norm(sun, axis=1) * delta), -1, 1))
        sigma = [r.get("measured_error") or -1. for r in rows]
        series.append(np.column_stack((t, (mag-mag.mean()) / max(mag.std(), 1e-8), sigma,
                                       np.full(len(t), BANDS.index(band)), angle)))
    x = np.concatenate(series)
    x[:, 0] -= x[:, 0].min()
    if not np.isfinite(x).all():
        raise ValueError("invalid observation inputs")
    return x


def _convex_rows(result, rows, ephemeris):
    # Recipe M retains dates and vectors but omits the distance-reduced magnitudes.
    # Recover those from the reception rows, using the original series shifts.
    series = defaultdict(list)
    for row in rows:
        series[row["survey"]].append(row)
    kept = {d["row_id"]: d["time_jd"] for d in result["decisions"] if d["kept"]}
    convex = []
    for epoch in result["separate"]["epochs"]:
        name = epoch["epoch_id"]
        members = series[name]
        if name == "Gaia_G" and "transit_id" in members[0]:
            members = _gaia_transits(members)
        selected = sorted((r for r in members if r["row_id"] in kept), key=lambda r: kept[r["row_id"]])
        reduced = _geometry(selected, ephemeris)["reduced_magnitude"]
        for row, mag, obs in zip(selected, reduced, epoch["observations"], strict=True):
            convex.append(dict(row_id=row["row_id"], survey=name, time_jd=kept[row["row_id"]],
                               magnitude=float(mag) - result["audit"]["shifts"][name],
                               sun_vector=obs["sun_asteroid_ecliptic_j2000_au"],
                               observer_vector=obs["observer_asteroid_ecliptic_j2000_au"]))
    return convex


def arrays_for(payload, convex, errors):
    rows = measurements(payload)
    dates = np.array([r["time_jd"] for e in payload["epochs"] for r in e["observations"]])
    if not np.array_equal(rows[:, 0], dates - dates.min()):
        raise ValueError("Network rows differ from the retained emission times")

    ids = [r["row_id"] for r in convex]
    bands = np.array([r["survey"] for r in convex])
    matrix = np.array([[r["time_jd"], 10 ** (-.4 * r["magnitude"]), *r["sun_vector"],
                        *r["observer_vector"]] for r in convex])
    if (len(set(ids)) != len(dates) or not np.array_equal(matrix[:, 0], dates) or
            not np.array_equal([BANDS.index(b) for b in bands], rows[:, 3])):
        raise ValueError("Convex and network rows differ in identity, time or band order")
    sigma = np.array([errors[key] for key in ids])
    # Preserve E6's within-band median and its fallback to the pooled median.
    valid = np.isfinite(sigma) & (sigma > 0)
    if not valid.any():
        raise ValueError("no usable magnitude uncertainty")
    for band in np.unique(bands[~valid]):
        same = (bands == band) & valid
        sigma[(bands == band) & ~valid] = np.median(sigma[same] if same.any() else sigma[valid])
    return dict(rows=rows, matrix=matrix, bands=bands, sigma=sigma, row_ids=np.array(ids))


def view_failure(audit, regime):
    if audit["failure_reason"]:
        return audit["failure_reason"]
    if regime == "rich" and len(audit["counts"]["after_s5b"]) < 2:
        return "fewer_than_two_usable_survey_filter_series"


def prepare_view(rows, *, object_id, regime, ephemeris=None):
    """Return the separate payload, network arrays and any rejection reason.

    Supply calibrate() rows in catalogue order with magnitude uncertainty
    sigma (NaN if unavailable). Use the same object_id for both views.
    """
    if regime == "thin":
        rows = capped_ztf(rows, object_id, ephemeris)
        if not rows:
            return None, None, "no ZTF rows"
    elif regime != "rich":
        raise ValueError("Expected rich or thin")
    result = calibrate(rows, object_id=object_id, ephemeris=ephemeris)
    reason = view_failure(result["audit"], regime)
    if reason:
        return None, None, reason
    convex = _convex_rows(result, rows, ephemeris)
    payload = result["separate"]
    errors = {r["row_id"]: r["sigma"] for r in rows}
    return payload, arrays_for(payload, convex, errors), None
