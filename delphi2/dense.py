"""Recipe D for dense DAMIT lightcurves at their supplied emission times."""

import hashlib
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .geometry import C_AU_PER_DAY
from .observations import Observation, ObservationEpoch

SUN = "sun_asteroid_ecliptic_j2000_au"
OBSERVER = "observer_asteroid_ecliptic_j2000_au"
LIMIT = 1.0
SPACECRAFT_AU = 0.5
KEPLER_LAUNCH_JD = 2454898.0


def _read_lc(path):
    """Read calibrated flags and observations from the same block headers."""
    try:
        tokens = path.read_text(encoding="ascii").split()
        count = int(tokens[0])
        cursor, flags, epochs = 1, {}, []
        for epoch_index in range(count):
            n_points, calibrated = int(tokens[cursor]), int(tokens[cursor + 1])
            if n_points < 0 or calibrated not in (0, 1):
                raise ValueError("invalid DAMIT epoch header")
            cursor += 2
            raw = np.asarray(tokens[cursor : cursor + 8 * n_points], dtype=np.float64).reshape(n_points, 8)
            cursor += 8 * n_points
            observations = tuple(
                Observation(
                    time_jd=float(row[0]),
                    relative_brightness=float(row[1]),
                    sun_asteroid_ecliptic_j2000_au=tuple(row[2:5]),
                    observer_asteroid_ecliptic_j2000_au=tuple(row[5:8]),
                )
                for row in raw
            )
            epoch_id = f"damit-epoch-{epoch_index:04d}"
            flags[epoch_id] = bool(calibrated)
            epochs.append(ObservationEpoch(epoch_id, observations))
    except (OSError, UnicodeDecodeError, IndexError, ValueError) as exc:
        raise ValueError(f"cannot parse lightcurve file {path}: {exc}") from exc
    if cursor != len(tokens) or not flags:
        raise ValueError(f"invalid DAMIT lightcurve length in {path}")
    return epochs, flags


def _rows_hash(times, brightness) -> str:
    order = np.lexsort((np.asarray(brightness, float), np.asarray(times, float)))
    data = np.stack([np.asarray(times, float)[order], np.asarray(brightness, float)[order]])
    return hashlib.sha1(data.tobytes()).hexdigest()


def _serialize(epochs):
    return [{"epoch_id": e.epoch_id,
             "observations": [{k: v for k, v in asdict(o).items() if k != "measured_error"}
                              for o in e.observations]} for e in epochs]


def _angle(a, b):
    cosine = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def _check_block(epoch, ephemeris):
    rows = epoch["observations"]
    dates = np.array([r["time_jd"] for r in rows])
    # DAMIT gives emission dates. Keep the asteroid fixed and solve for reception.
    sun = -ephemeris.asteroid(dates)
    observer = sun + ephemeris.earth(dates)
    for _ in range(4):
        arrival = dates + np.linalg.norm(observer, axis=1) / C_AU_PER_DAY
        earth = ephemeris.earth(arrival)
        observer = sun + earth
    if not np.isfinite(observer).all():
        return "unchecked"

    stored_sun = np.array([r[SUN] for r in rows])
    stored_obs = np.array([r[OBSERVER] for r in rows])
    sun_error = _angle(stored_sun, sun).max()
    obs_error = _angle(stored_obs, observer).max()
    if not np.isfinite([sun_error, obs_error]).all():
        raise ValueError(f"Invalid direction in {epoch['epoch_id']}")
    far = np.linalg.norm(stored_obs - stored_sun - earth, axis=1).min() > SPACECRAFT_AU
    if sun_error <= LIMIT and far and dates.min() >= KEPLER_LAUNCH_JD:
        return  # Keep the spacecraft's own observer directions.
    if max(sun_error, obs_error) > LIMIT:
        for row, s, o in zip(rows, sun, observer, strict=True):
            row[SUN], row[OBSERVER] = s.tolist(), o.tolist()
        return "replaced"


def dense_view(path, *, object_id, known_period=None, ephemeris=None):
    """Read a local lc.txt and keep the first copy of each non-singleton lightcurve.

    Pass the grouped payload to predict_axes. Optional known_period metadata
    contains hours and provenance and does not affect selection. Supply an
    Ephemeris to check directions, or a list in priority order for multiple
    date ranges. Each block must fit entirely within one grid.
    """
    epochs, flags = _read_lc(Path(path))
    kept, duplicates, singletons, seen = [], [], [], set()
    for epoch in _serialize(epochs):
        oid = epoch["epoch_id"]
        rows = epoch["observations"]
        key = _rows_hash([r["time_jd"] for r in rows], [r["relative_brightness"] for r in rows])
        if len(rows) < 2:
            singletons.append(oid)
        elif key in seen:
            duplicates.append(oid)
        else:
            seen.add(key)
            kept.append(epoch)
    payload = {"object_id": object_id, "known_period": known_period, "epochs": kept}
    view = {"grouped": payload, "separate": payload, "flags": {e["epoch_id"]: flags[e["epoch_id"]] for e in kept},
            "blocks": len(epochs), "duplicates": duplicates, "singletons": singletons}
    if ephemeris is not None:
        grids = ephemeris if isinstance(ephemeris, list) else [ephemeris]
        view.update(replaced=[], unchecked=[])
        for epoch in kept:
            for grid in grids:
                status = _check_block(epoch, grid)
                if status != "unchecked":
                    break
            else:
                status = "unchecked"
            if status:
                view[status].append(epoch["epoch_id"])
    return view
