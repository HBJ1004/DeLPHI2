"""Command line for one asteroid's survey photometry."""

import argparse
import csv
import json
import math
import sys
from decimal import Decimal
from pathlib import Path

from . import Ephemeris, calibrate, predict_axes, search_periods
from .periods.rank import rank_periods
from .periods.views import capped_ztf, view_failure

FIELDS = ("source_jd", "source_time_scale", "magnitude", "survey")
VECTORS = ("sun_x", "sun_y", "sun_z", "observer_x", "observer_y", "observer_z")
GAIA_OFFSETS = ("x_gaia_geocentric", "y_gaia_geocentric", "z_gaia_geocentric")


def read_row(raw, line, daily):
    def number(field):
        try:
            value = float(raw.get(field))
            if math.isfinite(value):
                return value
        except (TypeError, ValueError):
            pass
        raise ValueError(f"CSV line {line} needs a finite number in '{field}'.")

    survey = (raw["survey"] or "").strip()
    scale = (raw["source_time_scale"] or "").strip().lower()
    if not survey or not scale:
        raise ValueError(f"CSV line {line} needs a survey and time scale.")
    row = dict(row_id=line, source_jd=number("source_jd"), source_time_scale=scale, survey=survey)
    if survey == "Gaia_G":
        row["transit_id"] = (raw.get("transit_id") or "").strip()
        if not row["transit_id"]:
            raise ValueError(f"CSV line {line} needs a transit_id for Gaia.")
        if daily and any(k in raw for k in GAIA_OFFSETS):
            row["observer_offset"] = [number(k) for k in GAIA_OFFSETS]
            # Preserve the native epoch precision until the transit has been averaged.
            row["gaia_epoch"] = float(Decimal(raw["source_jd"]) - Decimal("2455197.5"))
    row["magnitude"] = None if survey == "Gaia_G" and not raw["magnitude"] else number("magnitude")
    if not daily:
        row["sun_vector"] = [number(k) for k in VECTORS[:3]]
        row["observer_vector"] = [number(k) for k in VECTORS[3:]]
    return row


def read_rows(path, daily):
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        if daily and set(header).intersection(VECTORS):
            raise ValueError("Use either CSV vectors or --vectors.")
        for field in FIELDS if daily else FIELDS + VECTORS:
            if field not in header:
                raise ValueError(f"Missing CSV column '{field}'.")
        for raw in reader:
            rows.append(read_row(raw, reader.line_num, daily))
    if not rows:
        raise ValueError("The CSV contains no observations.")
    return rows


def axis(vector):
    x, y, z = vector
    return {"longitude_deg": math.degrees(math.atan2(y, x)) % 360,
            "latitude_deg": math.degrees(math.atan2(z, math.hypot(x, y))),
            "vector": vector}


def read_input(args):
    rows = read_rows(args.csv, args.vectors is not None)
    ephemeris = None
    if args.vectors:
        try:
            ephemeris = Ephemeris.from_files(*args.vectors)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise ValueError("Each daily vector file needs JSON arrays 'jd' and 'xyz'.") from error
    return rows, ephemeris


def periods(args):
    rows, ephemeris = read_input(args)
    ztf_only = all(r["survey"] in ("ZTF_g", "ZTF_r") for r in rows)
    if ztf_only:
        if not args.asteroid_id:
            raise ValueError("ZTF-only period ranking requires --asteroid-id, for example --asteroid-id mpc:30.")
        rows = capped_ztf(rows, args.asteroid_id, ephemeris)
    data = calibrate(rows, object_id=args.asteroid_id or args.csv.stem, ephemeris=ephemeris)
    reason = view_failure(data["audit"], "thin" if ztf_only else "rich")
    if reason:
        return {"status": "unusable_input", "reason": reason, "periods": []}
    budget = args.budget or (8 if ztf_only else 1)
    picks = rank_periods(data["separate"], "thin" if budget == 8 else "rich")
    return {"status": "ok", "periods": picks}


def predict(args):
    rows, ephemeris = read_input(args)
    data = calibrate(rows, object_id=args.csv.stem, ephemeris=ephemeris,
                     period_hours=args.period, period_provenance="command line")
    if data["grouped"] is None:
        return {"status": "unusable_input", "reason": data["audit"]["failure_reason"],
                "periods_hours": [], "preparation": data["audit"]}

    periods = search_periods(data["separate"]) if args.search else args.period
    result = predict_axes(data["grouped"], periods)
    if result["status"] == "ok":
        result["axes"] = [axis(vector) for vector in result["axes"]]
    result["periods_hours"] = [args.period] if args.period is not None else periods or []
    result["preparation"] = data["audit"]
    return result


def main():
    argv = sys.argv[1:]
    ranking = argv[:1] == ["periods"]
    if ranking:
        argv = argv[1:]
        parser = argparse.ArgumentParser(prog="delphi2 periods", description="Rank trial periods for inversion.")
        parser.add_argument("--asteroid-id", help="required for ZTF-only data, e.g. mpc:30")
        parser.add_argument("--budget", type=int, choices=(1, 8), help="percent of coarse frequency cells to keep")
    else:
        parser = argparse.ArgumentParser(description="Estimate three asteroid spin axes.",
                                         epilog="Use delphi2 periods --help to rank trial periods for inversion.")
        mode = parser.add_mutually_exclusive_group(required=True)
        mode.add_argument("--period", type=float, metavar="HOURS", help="use a known period")
        mode.add_argument("--search", action="store_true", help="search for candidate periods")
        mode.add_argument("--no-period", action="store_true", help="skip period search")
    parser.add_argument("csv", type=Path, help="observations of one asteroid")
    parser.add_argument("--vectors", nargs=2, metavar=("ASTEROID", "EARTH"), required=ranking,
                        help="daily vector JSON files for a CSV without vectors")
    args = parser.parse_args(argv)
    if not ranking and args.period is not None and (not math.isfinite(args.period) or args.period <= 0):
        parser.exit(2, "The period must be a positive number of hours.\n")
    try:
        result = periods(args) if ranking else predict(args)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"{error}\n")
