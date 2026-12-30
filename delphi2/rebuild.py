"""Match public observations to one asteroid's frozen preparation decisions.

A view directory contains series.csv.gz and selection.csv.gz. Its siblings
share keys/<source>.csv.gz. Read the original files with public_rows, then
pass their combined rows, the view directory and an Ephemeris to apply_tables.
Point indices and occurrences start at zero. Keep catalogue order when
assigning them. Once keyed, rows may arrive in any order.

    rows = public_rows("fink", "30.json")
    view = apply_tables(rows, "tables/asteroid_117/gr", ephemeris)
    axes = predict_axes(view["grouped"])
"""

import csv
import gzip
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from astropy.utils import iers

from .dense import _read_lc, _serialize
from .geometry import C_AU_PER_DAY
from .photometry import CUTOFF_JD, MPC_SURVEYS, _asassn, _fink_detections, _jd, gaia_ccds
from .prepare import _gaia_transits, _geometry, phase_magnitude, sphere_brightness

KEYS = {
    "fink": ("i:candid",),
    "astdys": ("station", "native_date_sha256", "filter", "ra", "dec", "occurrence"),
    "atlas": ("obs", "kast", "filter", "dx", "dy", "occurrence"),
    "asassn": ("record",),
    "gaia-dr3": ("observation_id", "transit_id"),
    "gaia-dr4": ("observation_id", "transit_id"),
    "damit": ("epoch_id", "point"),
    "alcdef": ("file", "block", "point"),
}
SURVEYS = {
    "ZTF": ("ZTF_g", "ZTF_r"), "ATLAS": ("ATL_c", "ATL_o"), "Gaia": ("Gaia_G",),
    "PanSTARRS": ("PS12_w",), "Catalina": ("Cat_G",), "MtLemmon": ("MtL_G",),
    "ASASSN": ("AS_V",), "USNO": ("USNO_V",),
}


def _positive(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) and value > 0 else math.nan


def _gaia_sigma(raw):
    flux, error = _positive(raw.get("g_flux")), _positive(raw.get("g_flux_error"))
    return (2.5 / math.log(10)) * error / flux


def _astdys(stream, number):
    for line in stream:
        if not line.startswith(f" {number} ") or len(line) < 183:
            continue
        mag, band, station = line[156:161].strip(), line[161].strip(), line[180:183]
        name = MPC_SURVEYS.get((station, band))
        if not name or "." not in mag or len(mag.split(".")[1]) != 2:
            continue
        year, month, day = line[17:38].split()
        jd = _jd(int(year), int(month), float(day))
        # The native date includes a fractional day. Match it without publishing times.
        date_key = hashlib.sha256(line[17:38].strip().encode("ascii")).hexdigest()
        key = station, date_key, band, line[50:62], line[103:115]
        yield name, jd, float(mag), key, {"sigma": _positive(line[162:168])}


def _atlas(stream, packed):
    header = None
    for line in stream:
        if line.startswith("HEADER"):
            header = [t for t in line.split()[1:] if t != "#"]
            continue
        if not header:
            continue
        row = dict(zip(header, line.split()))
        if row.get("desig", row.get("kast")) != packed or row["filt"] not in ("c", "o"):
            continue
        native = float(row.get("MJD_ob", row.get("MJD")))
        mjd = native + float(row["delta"]) / C_AU_PER_DAY
        key = row["obs"], row["kast"], row["filt"], row["dx"], row["dy"]
        extra = {"mjd": native, "sigma": _positive(row.get("dm"))}
        yield "ATL_" + row["filt"], mjd + 2400000.5, float(row["m"]), key, extra


def public_rows(source, path, number=None):
    """Read one asteroid. Supply the number for AstDyS and packed number for ATLAS.

    ASAS-SN records are in CDS order within this asteroid's flag-1 TSV.
    Gaia uses the native observation CSV. DAMIT uses lc.txt.
    """
    path = Path(path)
    if source == "fink":
        return [dict(row, source=source, key=(row["row_id"],), sigma=sigma)
                for row, sigma in _fink_detections(json.loads(path.read_bytes()))]
    if source in ("gaia-dr3", "gaia-dr4"):
        with path.open() as stream:
            return [dict(row, source=source, key=(raw["observation_id"], raw["transit_id"]), sigma=_gaia_sigma(raw))
                    for row, raw in zip(gaia_ccds(path), csv.DictReader(stream), strict=True)]
    if source == "damit":
        epochs, _ = _read_lc(path)
        rows = []
        for epoch in _serialize(epochs):
            name = epoch["epoch_id"]
            rows.extend(dict(source=source, key=(name, i), row_id=f"{name}:{i}", survey=name, observation=obs)
                        for i, obs in enumerate(epoch["observations"]))
        return rows
    if source == "asassn":
        return [dict(source=source, key=(i,), row_id=f"AS_V:{i}", survey="AS_V",
                     source_jd=jd, source_time_scale="utc", magnitude=mag, sigma=_positive(error))
                for i, (jd, mag, error) in enumerate(_asassn(path))]
    if source not in ("astdys", "atlas") or number is None:
        raise ValueError("Expected AstDyS or ATLAS with an asteroid number")
    counts, occurrences = Counter(), Counter()
    rows = []
    with path.open() as stream:
        parse = _astdys if source == "astdys" else _atlas
        for name, jd, mag, key, extra in parse(stream, number):
            if jd < CUTOFF_JD:
                rows.append(dict(source=source, key=(*key, occurrences[key]),
                                 row_id=f"{name}:{counts[name]}", survey=name,
                                 source_jd=jd, source_time_scale="utc", magnitude=mag, **extra))
                counts[name] += 1
                occurrences[key] += 1
    return rows


def alcdef_rows(blocks):
    """Key ALCDEF blocks with their published light-time and distance flags.

    block_id is filename#block (one-based). points are the block's distinct
    (JD, magnitude) pairs. ltc_days is the signed LTCDays already applied
    to JD, zero otherwise. distance_reduced means ReducedMags was AVG.
    """
    rows = []
    for block in blocks:
        name = block["block_id"]
        filename, index = name.rsplit("#", 1)
        for i, (jd, mag) in enumerate(sorted(set(map(tuple, block["points"])))):
            rows.append(dict(source="alcdef", key=(filename, index, i), row_id=f"{name}:{i}", survey=name,
                             source_jd=jd - block["ltc_days"], source_time_scale="utc",
                             magnitude=mag, distance_reduced=block["distance_reduced"]))
    return rows


def _write(path, fields, rows):
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(fields)
    writer.writerows(rows)
    path.write_bytes(gzip.compress(text.getvalue().encode(), mtime=0))


def _read(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _digest(row):
    content = {k: v for k, v in row.items() if k not in ("row_id", "key")}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:16]


def write_tables(rows, result, tables, *, directions=None, inversion=False):
    """Write shared public keys and the decisions for one calibrate or dense_view result.

    Pass the full source rows even for a filtered view. Only rows passed to
    calibrate appear in its selection. Dense directions map changed epoch IDs
    to the supplying vector grid, or identify spacecraft blocks.
    """
    tables = Path(tables)
    keys = tables.parent / "keys"
    keys.mkdir(parents=True, exist_ok=True)
    tables.mkdir(exist_ok=True)
    by_source = defaultdict(list)
    by_id = {}
    for row in rows:
        by_source[row["source"]].append((row["row_id"], *row["key"], _digest(row)))
        by_id[row["row_id"]] = row
    if len(by_id) != len(rows):
        raise ValueError("Duplicate local row ID")
    for source, records in by_source.items():
        _write(keys / f"{source}.csv.gz", ("row_id", *KEYS[source], "row_digest"), records)

    payload = result.get("grouped", result) or {}
    period = payload.get("known_period") or {}
    audit = result.get("audit", {})
    if "decisions" in result:
        decisions = result["decisions"]
    else:
        kept = {e["epoch_id"] for e in payload["epochs"]}
        decisions = [dict(row_id=r["row_id"], survey=r["survey"], kept=r["survey"] in kept,
                          season=r["survey"] if r["survey"] in kept else None) for r in rows]
    _write(tables / "selection.csv.gz", ("source", "row_id", "kept", "season"),
           ((by_id[d["row_id"]]["source"], d["row_id"], int(d["kept"]), d["season"])
            for d in decisions))
    names = sorted({d["survey"] for d in decisions}) or [""]
    params = audit.get("phase_parameters") or (None, None, None)
    oid = payload.get("object_id", result.get("object_id", tables.parent.name))
    if inversion:
        _write(tables / "series.csv.gz", ("object_id", "failure_reason", "survey", "shift"),
               ((oid, result["failure_reason"], name, shift) for name, shift in audit["shifts"].items()))
        return
    _write(tables / "series.csv.gz",
           ("object_id", "hours", "provenance", "failure_reason", "survey", "shift",
            "a0", "d_rad", "k_per_rad", "reference", "directions"),
           ((oid, period.get("hours"), period.get("provenance"),
             result.get("failure_reason", audit.get("failure_reason")), name, audit.get("shifts", {}).get(name),
             *params, audit.get("flux_reference_magnitude"), (directions or {}).get(name))
            for name in names))


def _match(rows, tables):
    public = {}
    for row in rows:
        key = row["source"], tuple(map(str, row["key"]))
        if key in public:
            raise ValueError(f"Duplicate public key {key}")
        public[key] = row
    decisions = _read(tables / "selection.csv.gz")
    keys = {}
    for source in sorted({d["source"] for d in decisions}):
        for record in _read(tables.parent / "keys" / f"{source}.csv.gz"):
            keys[source, record["row_id"]] = tuple(record[k] for k in KEYS[source]), record["row_digest"]
    series = defaultdict(list)
    for d in decisions:
        source, rid = d["source"], d["row_id"]
        key, digest = keys[source, rid]
        row = public.get((source, key))
        if row is None:
            raise ValueError(f"Missing public row for {source} {rid}, key {key}")
        if _digest(row) != digest:
            raise ValueError(f"Changed public row for {source} {rid}")
        series[row["survey"]].append(dict(row, row_id=rid, season=d["season"] if d["kept"] == "1" else None))
    return series


def _atlas_removed(rows):
    # Keep the closest detection per exposure, then omit ambiguous times.
    nearest = {}
    for row in rows:
        obs, _, _, dx, dy, _ = row["key"]
        distance = sum(round(float(x) * 10) ** 2 for x in (dx, dy))
        if obs not in nearest or distance < nearest[obs][0]:
            nearest[obs] = distance, row
    groups = defaultdict(list)
    for obs, (_, row) in nearest.items():
        groups[obs[:3], row["mjd"]].append(row["row_id"])
    return {r["row_id"] for r in rows} - {ids[0] for ids in groups.values() if len(ids) == 1}


def _atlas_views(rows, oid, origin):
    def rank(i):
        key = f"20261207|{oid}|{rows[i]['row_id']}"
        return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64

    bins = defaultdict(list)
    for i, row in enumerate(rows):
        bins[int((row["source_jd"] - origin) // 30)].append(i)
    for indices in bins.values():
        indices.sort(key=rank)
    for cap in (2, 5, 10, 15, 20, 30):
        kept = sorted(i for indices in bins.values() for i in indices[:cap])
        yield f"ATLAS-cap-{cap}", [rows[i] for i in kept]
    for years in (1, 2, 3, 5):
        yield f"ATLAS-years-{years}", [r for r in rows if r["source_jd"] < origin + years * 365.25]


def data_views(public_rows, tables, *, clean=False):
    """Yield (condition, native rows) for the HQ survey table. Refit each with calibrate.

    With clean=True, yield only the repeat-cleaned all-survey and ATLAS cases.
    Caps refill in the original 30-day bins and year cuts keep the original start.
    """
    tables = Path(tables)
    oid = _read(tables / "series.csv.gz")[0]["object_id"]
    series = _match(public_rows, tables)
    rows = [r for group in series.values() for r in group]
    atlas = [r for r in rows if r["survey"] in SURVEYS["ATLAS"]]
    origin = min(r["source_jd"] for r in atlas)
    if clean:
        removed = _atlas_removed(atlas)
        atlas = [r for r in atlas if r["row_id"] not in removed]
        yield "all", [r for r in rows if r["row_id"] not in removed]
        yield "ATLAS", atlas
    else:
        yield "all", rows
        groups = [(name, (name,)) for name in SURVEYS]
        pairs = combinations(("ATLAS", "ZTF", "Gaia", "Catalina", "ASASSN"), 2)
        groups.extend(("+".join(pair), pair) for pair in pairs)
        for drop in ("ATLAS", "ZTF"):
            groups.append((f"all-minus-{drop}", [name for name in SURVEYS if name != drop]))
        for condition, names in groups:
            keys = {band for name in names for band in SURVEYS[name]}
            selected = [r for r in rows if r["survey"] in keys]
            if selected:
                yield condition, selected
    yield from _atlas_views(atlas, oid, origin)


def _observation(data, i, value):
    return {"time_jd": float(data["emission_jd_tdb"][i]), "relative_brightness": float(value),
            "sun_asteroid_ecliptic_j2000_au": data["sun_vector"][i].tolist(),
            "observer_asteroid_ecliptic_j2000_au": data["observer_vector"][i].tolist()}


def _survey_series(series, corrections, geometry):
    for name, fit in corrections.items():
        rows = series[name]
        if not any(r["season"] for r in rows):
            continue
        if name == "Gaia_G":
            rows = _gaia_transits(rows)
        data = _geometry(rows, geometry)
        times = data["emission_jd_tdb"]
        kept = sorted((i for i, row in enumerate(rows) if row["season"]),
                      key=lambda i: times[i])
        yield name, fit, rows, data, kept


def _survey_epochs(series, corrections, geometry):
    grouped, separate = [], []
    for name, fit, rows, data, kept in _survey_series(series, corrections, geometry):
        alpha = data["phase_rad"][kept]
        params = (float(fit[k]) for k in ("a0", "d_rad", "k_per_rad"))
        phase = -2.5 * np.log10(sphere_brightness(alpha)) + phase_magnitude(alpha, *params)
        residual = data["reduced_magnitude"][kept] - phase - float(fit["shift"])
        flux = np.power(10.0, -0.4 * (residual - float(fit["reference"])))
        seasons = defaultdict(list)
        for i, value in zip(kept, flux, strict=True):
            seasons[rows[i]["season"]].append(_observation(data, i, value))
        grouped.extend(dict(epoch_id=k, observations=v) for k, v in seasons.items())
        separate.append(dict(epoch_id=name, observations=[obs for group in seasons.values() for obs in group]))
    return grouped, separate


def _inversion(series, corrections, geometry):
    shifts = {name: float(fit["shift"]) for name, fit in corrections.items()}
    counts, ids, errors, lines = {}, [], [], []
    for name, _, rows, data, kept in _survey_series(series, corrections, geometry):
        counts[name] = len(kept)
        lines.append(f"{len(kept)} 1")
        for i in kept:
            magnitude = float(data["reduced_magnitude"][i]) - shifts[name]
            values = (data["emission_jd_tdb"][i], 10 ** (-.4 * magnitude),
                      *data["sun_vector"][i], *data["observer_vector"][i])
            lines.append(" ".join(f"{v:.17g}" for v in values))
            ids.append(rows[i]["row_id"])
            sigma = rows[i]["sigma"]
            errors.append(sigma if math.isfinite(sigma) and sigma > 0 else None)
    info = dict(points=len(ids), series=counts, magnitude_offsets=shifts, row_ids=ids, sigma_mag=errors)
    return {"input.json": info, "photometry.lc": "\n".join([str(len(counts)), *lines]) + "\n"}


def _dense_epochs(series, corrections, geometry):
    epochs = []
    for name, rows in series.items():
        kept = [r for r in rows if r["season"]]
        if not kept:
            continue
        if kept[0]["source"] == "alcdef":
            data = _geometry(kept, geometry)
            reduced = (np.array([r["magnitude"] for r in kept]) if kept[0]["distance_reduced"]
                       else data["reduced_magnitude"])
            flux = 10 ** (-0.4 * (reduced - np.median(reduced)))
            obs = [_observation(data, i, value) for i, value in enumerate(flux)]
        else:
            obs = [r["observation"].copy() for r in kept]
        grid = corrections[name]["directions"]
        if grid and grid != "spacecraft":
            vectors = geometry[grid]
            dates = np.array([o["time_jd"] for o in obs])
            sun = -vectors.asteroid(dates)
            observer = sun + vectors.earth(dates)
            for _ in range(4):
                arrival = dates + np.linalg.norm(observer, axis=1) / C_AU_PER_DAY
                observer = sun + vectors.earth(arrival)
            for o, s, v in zip(obs, sun, observer, strict=True):
                o["sun_asteroid_ecliptic_j2000_au"] = s.tolist()
                o["observer_asteroid_ecliptic_j2000_au"] = v.tolist()
        epochs.append(dict(epoch_id=kept[0]["season"], observations=obs))
    return epochs


def apply_tables(public_rows, tables, geometry=None):
    """Rebuild network inputs or the inversion input.json object and photometry.lc text.

    For corrected DAMIT blocks supply a mapping of grid names to Ephemeris
    objects. Other DAMIT blocks use their own vectors and emission times.
    """
    tables = Path(tables)
    series = _match(public_rows, tables)
    fits = _read(tables / "series.csv.gz")
    first = fits[0]
    # A cohort point-count cut can reject an otherwise valid prepared view.
    if first["failure_reason"]:
        return {"grouped": None, "separate": None}
    corrections = {r["survey"]: r for r in fits}
    if "a0" not in first:
        with iers.conf.set_temp("auto_download", False):
            return _inversion(series, corrections, geometry)
    period = None
    if first["hours"]:
        period = dict(hours=float(first["hours"]), provenance=first["provenance"])
    info = dict(object_id=first["object_id"], known_period=period)
    with iers.conf.set_temp("auto_download", False):
        if first["a0"]:
            info = {"schema": "delphi.k3-observations.v1", **info}
            grouped, separate = _survey_epochs(series, corrections, geometry)
        else:
            grouped = separate = _dense_epochs(series, corrections, geometry)
    return {"grouped": dict(info, epochs=grouped), "separate": dict(info, epochs=separate)}
