"""Recipe M for one asteroid observed in one or more survey/filter series."""

from collections import Counter, defaultdict
from itertools import product

import numpy as np
from astropy.time import STANDARD_TIME_SCALES, Time
from astropy.utils import iers
from scipy.optimize import least_squares

from .geometry import C_AU_PER_DAY, equatorial_to_ecliptic
from .observations import KnownPeriod

FIT_STARTS = tuple(product((0.1, 1.0), np.radians((1.0, 5.0, 20.0)), (0.05, 0.3, 0.8)))
ZERO_TOLERANCE = 1e-12
GEOMETRY_SCALARS = ("r_au", "delta_au", "phase_rad", "emission_jd_tdb")


def _observing_tdb(rows):
    dates = np.asarray([row["source_jd"] for row in rows], dtype=float)
    scales = np.asarray([row["source_time_scale"].lower() for row in rows])
    times = np.empty_like(dates)
    # Disable both Earth orientation and leap-second downloads before the first conversion.
    with iers.conf.set_temp("auto_download", False):
        for scale in np.unique(scales):
            selected = scales == scale
            times[selected] = Time(dates[selected], format="jd", scale=scale).tdb.jd
    return times


def _gaia_transits(rows):
    transits = defaultdict(list)
    for row in rows:
        transits[row["transit_id"]].append(row)

    averaged = []
    for members in transits.values():
        first = next((row for row in members if row["magnitude"] is not None), None)
        if first is None:
            continue
        row = {**first, "member_row_ids": [member["row_id"] for member in members]}
        mixed = len({r["source_time_scale"] for r in members}) > 1
        if "gaia_epoch" in first and not mixed:
            # Average the native times before adding the JD origin, as in the rebuild.
            epoch, *offset = np.mean([(r["gaia_epoch"], *r["observer_offset"])
                                      for r in members], axis=0)
            row.update(source_jd=2455197.5 + epoch, observer_offset=offset)
            row.pop("sun_vector", None)
            row.pop("observer_vector", None)
        else:
            if mixed:
                row.update(source_jd=np.mean(_observing_tdb(members)), source_time_scale="tdb")
            else:
                row["source_jd"] = np.mean([r["source_jd"] for r in members])
            for field in ("sun_vector", "observer_vector", "observer_offset"):
                if field in first:
                    row[field] = np.mean([r[field] for r in members], axis=0)
        for field in GEOMETRY_SCALARS:
            row.pop(field, None)
        averaged.append(row)
    return sorted(averaged, key=lambda row: (row["source_jd"], row["magnitude"],
                                             tuple(row.get("observer_offset", ()))))


def _geometry(rows, ephemeris):
    def column(name):
        return np.asarray([row[name] for row in rows], dtype=float)

    magnitude = column("magnitude")
    if "sun_vector" in rows[0]:
        sun, observer = column("sun_vector"), column("observer_vector")
        if all(field in rows[0] for field in GEOMETRY_SCALARS):
            # The rebuild stores vectors via unit-vector scaling. Retain its original geometry arithmetic.
            r, delta, alpha, emission = (column(field) for field in GEOMETRY_SCALARS)
        else:
            r, delta = np.linalg.norm(sun, axis=1), np.linalg.norm(observer, axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                cosine = np.sum((sun / r[:, None]) * (observer / delta[:, None]), axis=1)
            alpha = np.arccos(np.clip(cosine, -1, 1))
            emission = _observing_tdb(rows) - delta / C_AU_PER_DAY
    elif ephemeris is not None:
        offset = (equatorial_to_ecliptic(column("observer_offset"))
                  if "observer_offset" in rows[0] else None)
        sun_u, observer_u, r, delta, alpha, emission = ephemeris.geometry(_observing_tdb(rows), offset)
        sun, observer = sun_u * r[:, None], observer_u * delta[:, None]
    else:
        raise ValueError("Each series requires geometry vectors or an ephemeris")
    if (np.any(r <= 0) or np.any(delta <= 0) or not all(np.isfinite(values).all() for values in (
            magnitude, sun, observer, r, delta, alpha, emission))):
        raise ValueError("Non-finite photometry or invalid geometry")
    reduced = magnitude - 5 * np.log10(r * delta)
    return {"emission_jd_tdb": emission, "sun_vector": sun, "observer_vector": observer,
            "reduced_magnitude": reduced, "phase_rad": alpha}


def sphere_brightness(alpha):
    """Unit-opposition sphere for the pilot facet law (Mottola et al. 2020, A4)."""
    ls = np.ones_like(alpha)
    half = alpha[alpha > 0] / 2
    ls[alpha > 0] += np.sin(half) * np.tan(half) * np.log(np.tan(half / 2))
    lambert = (np.sin(alpha) + (np.pi - alpha) * np.cos(alpha)) / np.pi
    # At opposition, the facet integrals are pi/2 (LS) and 2*pi/3 (Lambert).
    weight = 0.1 * 4 / 3
    brightness = (ls + weight * lambert) / (1 + weight)
    return np.where(alpha == np.pi, 0.0, brightness)


def phase_magnitude(alpha, a0, d_rad, k_per_rad):
    alpha = np.asarray(alpha, dtype=float)
    brightness = a0 * np.exp(-alpha / d_rad) + k_per_rad * alpha + 1.0
    if np.any(brightness <= 0) or not np.isfinite(brightness).all():
        raise ValueError("The phase law must have finite positive brightness")
    return -2.5 * np.log10(brightness / (a0 + 1.0))


def phase_fit(alpha, corrected, group, weight):
    counts = np.bincount(group)
    scale = weight[group]
    phase_factor = -2.5 / np.log(10)

    def centered(values):
        return values - (np.bincount(group, weights=values) / counts)[group]

    def calculate(parameters):
        log_amplitude, d, q = parameters
        decay = np.exp(-alpha / d)
        opposition = np.expm1(log_amplitude) * decay
        return decay, opposition, opposition - q * fraction + 1

    def residual(parameters):
        _, _, brightness = calculate(parameters)
        return scale * centered(corrected - phase_factor * np.log(brightness))

    def jacobian(parameters):
        _, d, _ = parameters
        decay, opposition, brightness = calculate(parameters)
        return np.column_stack([
            -phase_factor * scale * centered(derivative)
            for derivative in ((opposition + decay) / brightness,
                               (opposition / brightness) * (alpha / d**2), -fraction / brightness)
        ])

    if np.ptp(alpha) <= ZERO_TOLERANCE:
        return 0.0, 1.0, 0.0
    fraction = alpha / alpha.max()
    best = None
    # S4's A0 is unbounded. Fit log(1 + A0) up to the largest finite float.
    for a0, d, q in FIT_STARTS:
        fitted = least_squares(
            residual, (np.log1p(a0), d, q), jac=jacobian,
            bounds=([0, 1e-4, 0], [np.log(np.finfo(float).max), np.pi, 1 - 1e-6]),
            max_nfev=2000, ftol=1e-10, xtol=1e-10, gtol=1e-10, loss="linear",
        )
        if fitted.success and (best is None or fitted.cost < best.cost):
            best = fitted
    if best is None:
        raise ValueError("None of the 18 recipe M phase-law fits converged")
    log_amplitude, d, q = best.x
    return float(np.expm1(log_amplitude)), float(d), float(-q / alpha.max())


def _fit_plain(alpha, reduced, group, names, audit):
    brightness = sphere_brightness(alpha)
    if np.any(brightness <= 0):
        raise ValueError("The sphere phase law must have positive brightness")
    sphere = -2.5 * np.log10(brightness)
    corrected = reduced - sphere
    keep = np.ones(alpha.size, dtype=bool)
    weight = np.ones(len(names))
    # The reference takes one unweighted fit and up to ten reweighted fits.
    for iteration in range(11):
        audit["iterations"] = iteration
        selected = group[keep]
        params = phase_fit(alpha[keep], corrected[keep], selected, weight)
        phase = sphere[keep] + phase_magnitude(alpha[keep], *params)
        centered = reduced[keep] - phase
        counts = np.bincount(selected)
        shifts = np.bincount(selected, weights=centered) / counts
        residual = centered - shifts[selected]
        sigma = np.sqrt(np.bincount(selected, weights=residual**2) / counts)
        within = np.abs(residual) <= 3 * sigma[selected]
        if (iteration > 0 and within.all()) or iteration == 10:
            audit.update(phase_parameters=params, shifts=dict(zip(names, shifts.tolist())))
            audit["counts"]["after_m5"] = dict(zip(names, counts.tolist()))
            audit["clip_capped"] = not within.all()
            corrected[keep] = residual
            return keep & (counts[group] >= 2), corrected
        keep[keep] = within
        weight = 1 / np.maximum(sigma, ZERO_TOLERANCE)


def _season_payloads(data, surveys, keep, object_id, known_period):
    separate = {"schema": "delphi.k3-observations.v1", "object_id": object_id,
                "known_period": known_period, "epochs": []}
    grouped = {**separate, "epochs": []}
    final = []
    times = data["emission_jd_tdb"]
    for name in sorted(set(surveys[keep])):
        selected = np.flatnonzero(keep & (surveys == name))
        selected = selected[np.argsort(times[selected], kind="stable")]
        # Split at adjacent gaps of at least 30 days, then omit singleton seasons.
        groups = [[selected[0]]]
        for i in selected[1:]:
            if times[i] - times[groups[-1][-1]] >= 30:
                groups.append([])
            groups[-1].append(i)
        rows = []
        for index, group in enumerate(g for g in groups if len(g) >= 2):
            season = f"{name}:group-{index:04d}"
            observations = []
            for i in group:
                row = {"time_jd": float(times[i]), "relative_brightness": 1.0,
                       "sun_asteroid_ecliptic_j2000_au": data["sun_vector"][i].tolist(),
                       "observer_asteroid_ecliptic_j2000_au": data["observer_vector"][i].tolist()}
                observations.append(row)
                final.append((i, row, season))
            grouped["epochs"].append({"epoch_id": season, "observations": observations})
            rows.extend(observations)
        if rows:
            separate["epochs"].append({"epoch_id": name, "observations": rows})
    return separate, grouped, final


def calibrate(rows, *, object_id, period_hours=None, period_provenance=None, ephemeris=None):
    """Return grouped epochs for predict_axes and separate series for period search.

    Use reception times in Julian days. The audit gives the individual series
    shifts, shared phase parameters (a0, d_rad, k_per_rad) and flux reference.
    Decisions follow input order. A retained Gaia transit is represented by
    its first CCD with photometry, with all member IDs listed on that decision.
    On rejection both payloads are None and audit gives the failure reason.

    Each input row supplies row_id, survey, source_jd, source_time_scale, and
    apparent magnitude. Geometry within a series comes from sun_vector and
    observer_vector (asteroid-centered ecliptic J2000 au at emission), or from
    the supplied ephemeris. Precomputed rebuild rows can include the original
    r_au, delta_au, phase_rad and emission_jd_tdb for exact arithmetic. Gaia CCD
    rows carry transit_id and can use the ephemeris with native gaia_epoch and
    geocentric equatorial observer_offset. Use magnitude=None for CCDs without
    reported photometry. Supply period hours and provenance for pole tokenization.
    """
    counts = {}
    audit = {"counts": counts, "shifts": {}, "phase_parameters": None, "iterations": 0, "clip_capped": False,
             "flux_reference_magnitude": None, "failure_reason": None}
    decisions = []
    result = {"grouped": None, "separate": None, "audit": audit, "decisions": decisions}

    series = defaultdict(list)
    for row in rows:
        scale = row["source_time_scale"]
        if not isinstance(scale, str) or scale.lower() not in STANDARD_TIME_SCALES:
            raise ValueError(f"Unsupported time scale: {scale}")
        decision = {"row_id": row["row_id"], "survey": row["survey"], "kept": False, "season": None}
        decisions.append(decision)
        series[row["survey"]].append({**row, "decision": decision})
    counts["input"] = {name: len(members) for name, members in series.items()}
    if series["Gaia_G"] and "transit_id" in series["Gaia_G"][0]:
        series["Gaia_G"] = _gaia_transits(series["Gaia_G"])
    counts["after_transits"] = {name: len(series[name]) for name in counts["input"]}
    names = sorted(name for name, members in series.items() if len(members) >= 20)
    counts["after_m1"] = {name: len(series[name]) for name in names}
    if not names:
        audit["failure_reason"] = "No series with at least 20 rows"
        return result

    selected_rows = [row for name in names for row in series[name]]
    group = np.repeat(np.arange(len(names)), [len(series[name]) for name in names])
    surveys = np.asarray(names)[group]
    try:
        pieces = [_geometry(series[name], ephemeris) for name in names]
        data = {key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]}
        counts["after_m2"] = counts["after_m1"].copy()
        keep, corrected = _fit_plain(data["phase_rad"], data["reduced_magnitude"], group, names, audit)
    except ValueError as error:
        audit["failure_reason"] = str(error)
        return result
    counts["after_short_series"] = dict(Counter(surveys[keep].tolist()))
    if not counts["after_short_series"]:
        audit["failure_reason"] = "No usable series after clipping"
        return result

    known_period = None
    if period_hours is not None:
        period = KnownPeriod(period_hours, period_provenance)
        known_period = {"hours": period.hours, "provenance": period.provenance}
    separate, grouped, final = _season_payloads(data, surveys, keep, object_id, known_period)
    indices = [i for i, _, _ in final]
    counts["after_s5b"] = dict(Counter(surveys[indices].tolist()))
    if not counts["after_s5b"]:
        audit["failure_reason"] = "No usable series after season grouping"
        return result
    reference = float(np.median(corrected[indices]))
    with np.errstate(over="ignore", under="ignore"):
        flux = np.power(10.0, -0.4 * (corrected[indices] - reference))
    if not np.isfinite(flux).all() or np.any(flux <= 0):
        audit["failure_reason"] = "Invalid relative flux after season grouping"
        return result
    audit["flux_reference_magnitude"] = reference
    for (i, observation, season), brightness in zip(final, flux, strict=True):
        observation["relative_brightness"] = float(brightness)
        row = selected_rows[i]
        decision = row["decision"]
        decision.update(kept=True, season=season, time_jd=observation["time_jd"])
        if "member_row_ids" in row:
            decision["member_row_ids"] = row["member_row_ids"]
    result.update(separate=separate, grouped=grouped)
    return result
