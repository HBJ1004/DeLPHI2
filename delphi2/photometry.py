"""Read Fink alerts, native Gaia CCDs and ground-based survey files."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .geometry import C_AU_PER_DAY

NAMES = {2: "ZTF_r", 1: "ZTF_g"}
MPC_SURVEYS = {
    ("703", "G"): "Cat_G",
    ("G96", "G"): "MtL_G",
    ("F51", "w"): "PS12_w",
    ("F52", "w"): "PS12_w",
    ("I41", "g"): "ZTF_g",
    ("I41", "r"): "ZTF_r",
    ("689", "V"): "USNO_V",
}
CUTOFF_JD = 2460310.5


def _finite(row, keys):
    return all(row.get(k) is not None and np.isfinite(float(row[k])) for k in keys)


def fink_rows(raw_rows):
    """Select g/r alerts and retain the original candidate ID through calibration."""
    return [row for row, _ in _fink_detections(raw_rows)]


def _fink_detections(raw_rows):
    seen = {}
    for raw in raw_rows:
        band = raw.get("i:fid")
        if band not in NAMES or not _finite(raw, ("i:jd", "i:magpsf", "i:sigmapsf")):
            continue
        jd, magnitude, sigma = (float(raw[k]) for k in ("i:jd", "i:magpsf", "i:sigmapsf"))
        if sigma <= 0:
            continue
        candid = raw["i:candid"]
        detection = (band, jd, magnitude, sigma)
        if candid in seen:
            if seen[candid] != detection:
                raise ValueError(f"Conflicting Fink photometry for candid {candid}")
            continue
        seen[candid] = detection
        # ZTF's alert schema dates the start of exposure.
        # https://zwickytransientfacility.github.io/ztf-avro-alert/schema.html
        yield {"row_id": candid, "survey": NAMES[band],
               "source_jd": jd + 15 / 86400, "source_time_scale": "utc",
               "magnitude": magnitude}, sigma


def gaia_ccds(path):
    """Yield native Gaia rows, including CCDs with no reported magnitude."""
    with Path(path).open() as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            epoch = float(row["epoch"])
            yield dict(row_id=f"Gaia_G:{i}", survey="Gaia_G", gaia_epoch=epoch,
                       transit_id=row["transit_id"], source_jd=2455197.5 + epoch,
                       source_time_scale="tcb", magnitude=float(row["g_mag"]) if row["g_mag"] else None,
                       observer_offset=[float(row[f"{axis}_gaia_geocentric"]) for axis in "xyz"])


def _jd(year, month, day):
    a = (14 - month) // 12
    y, m = year + 4800 - a, month + 12 * a - 3
    jdn = int(day) + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100 + y // 400 - 32045
    return jdn - 0.5 + (day - int(day))


def mpc(path, number):
    out = defaultdict(list)
    with open(path) as handle:
        for line in handle:
            if not line.startswith(f" {number} ") or len(line) < 183:
                continue
            mag, band, code = line[156:161].strip(), line[161].strip(), line[180:183]
            key = MPC_SURVEYS.get((code, band))
            if key is None or "." not in mag or len(mag.split(".")[1]) != 2:
                continue
            jd = _jd(int(line[17:21]), int(line[22:24]), float(line[25:].split()[0]))
            if jd < CUTOFF_JD:
                out[key].append((jd, float(mag)))
    return out


def _asassn(path):
    with open(path) as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5 or not parts[0].strip().isdigit():
                continue
            if parts[4].strip() != "1":
                continue
            jd = float(parts[1])
            if jd < CUTOFF_JD:
                yield jd, float(parts[2]), parts[3]


def asassn(path):
    """Read an already asteroid-filtered, five-column ASAS-SN TSV."""
    return {"AS_V": [(jd, mag) for jd, mag, _ in _asassn(path)]}


def atlas(path, packed):
    """Restore reception times for ATLAS v2 and use the apparent magnitude."""
    out = defaultdict(list)
    header = None
    with open(path) as handle:
        for line in handle:
            if line.startswith("HEADER"):
                header = [t for t in line.split()[1:] if t != "#"]
                if "MJD" not in header or "kast" not in header:
                    raise ValueError("ATLAS production input must have the SSCAT v2 header")
                continue
            parts = line.split()
            row = dict(zip(header, parts)) if header else None
            if row is None or row.get("desig", row.get("kast")) != packed:
                continue
            mjd = float(row.get("MJD_ob", row.get("MJD")))
            mjd += float(row["delta"]) / C_AU_PER_DAY
            jd = mjd + 2400000.5
            if jd < CUTOFF_JD and row["filt"] in ("c", "o"):
                out["ATL_" + row["filt"]].append((jd, float(row["m"])))
    return out
