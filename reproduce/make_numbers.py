"""Regenerate and check Paper II numbers from a verified deposit."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.stats import binomtest


CALIB = "calib-s-20261201-01"
M2P_RERUN = "m2p-rerun-20261209-01"
UNIFIED = f"{M2P_RERUN}/b4/scores.json"
PAPER_SCORES = f"{M2P_RERUN}/paper-scores/scores.json"
PERIOD_SCORES = f"{CALIB}/b7/paper-scores/scores.json"
BENCH = f"{CALIB}/b6/results.json"
SAME_RANGE = "bench-same-range-20261208-01/results.json"
NEEDS = f"{M2P_RERUN}/data-needs/scores.json"
PERIOD_NEEDS = "data-requirements-20261207-01/scores.json"
PREPARATION = "data-requirements-20261207-01/manifest.json"
SEEDING = f"{M2P_RERUN}/seeding/scores.json"
RETRAINED = "corrected-pretrain-check-20261225-01"
GAIA_CATALOGS = "gaia-papers-check-20261228-01/scores.json"
CORRECTIONS = "audit-fixes-20261229-01/corrections.json"
DENSE_GEOMETRY = "audit-fixes-20261229-01/dense-geometry-2.json"
LSST_SCORES = "audit-fixes-20261229-01/lsst-scores.json"
ATLAS_SCORES = "audit-fixes-20261229-01/atlas-scores.json"
CARRY_PHASE = "audit-fixes-20261229-01/carry-phase.json"
SETTINGS = "settings.json"
FINK = "predictions/fink.json"
LQ = "predictions/lq.json"
DENSE = "predictions/dense.json"
GAIA = "predictions/gaia.json"
DR4 = "predictions/gaia-dr4.json"
INPUTS = {}
EXPECTED = Path(__file__).resolve().parent / "expected"
MANIFEST_SHA256 = "7587015a16be7e291940da7b8511b6365912cccea3ad668e15aa06d031bcc0a6"
INVENTORY_SHA256 = "f2f5be32297a3ea926660a6a311df374d67f6eeb2a8be0c382c53e140a16133e"


def verified_inputs(data):
    manifest = (data / "MANIFEST.sha256").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise SystemExit("SHA-256 mismatch: MANIFEST.sha256")
    paths = {p.relative_to(data).as_posix(): p for p in (data / "inputs").rglob("*")
             if p.is_file() and not p.is_symlink()}
    files = {}
    for line in manifest.decode().splitlines():
        digest, name = line.split("  ", 1)
        if name not in paths:
            raise SystemExit(f"Missing or duplicate checksum input: {name}")
        content = paths.pop(name).read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise SystemExit(f"SHA-256 mismatch: {name}")
        files[name] = content
    if paths:
        raise SystemExit(f"Missing checksum: {min(paths)}")
    return {name.removeprefix("inputs/"): json.loads(content) for name, content in files.items()}


def axis_error(axes, refs):
    """Minimum error over reference poles for each supplied axis."""
    from delphi2.grid import axial_angular_error_deg

    if axes is None:
        return 90.
    angles = axial_angular_error_deg(np.asarray(axes)[..., None, :], refs)
    return np.min(angles, axis=-1)


def errors(prediction, refs):
    """Top, closest of the top two, closest of three. A null prediction is a failure."""
    if prediction is None:
        return 90., 90., 90.
    axes, scores = prediction["axes"], prediction["scores"]
    order = sorted(range(3), key=lambda i: -scores[i])
    first, second, third = axis_error(axes, refs)[order]
    return first, min(first, second), min(first, second, third)


def paired(first, second):
    """Resample asteroids in the saved order, restarting the generator for each comparison."""
    settings = INPUTS["predictions/bootstrap.json"]
    rng = np.random.default_rng(settings["seed"])
    draws = settings["draws"]
    a, b = np.asarray(first), np.asarray(second)
    delta = a - b
    tail = (a > 45).astype(float) - (b > 45)
    means, medians, tails = [], [], []
    for start in range(0, draws, 250):
        index = rng.integers(len(a), size=(min(250, draws - start), len(a)))
        means.extend(delta[index].mean(1))
        medians.extend(np.median(delta[index], axis=1))
        tails.extend(tail[index].mean(1))
    return {"n": len(a), "median": np.median(delta), "median_ci": np.quantile(medians, [.025, .975]),
            "mean": delta.mean(), "mean_ci": np.quantile(means, [.025, .975]),
            "second_median": np.median(b), "win_rate": np.mean(a < b),
            "tail45_share": np.mean(a > 45), "baseline_tail45_share": np.mean(b > 45),
            "tail45_difference": tail.mean(), "tail45_difference_ci": np.quantile(tails, [.025, .975])}


def survey_scores(rows, sample):
    # The primary LQ sample has its own point floor and 271-start Carry fits.
    extended = sample == "extended"
    if not extended:
        rows = [r for r in rows if r["primary"]]
    poles = [r["pooled" if extended else "carry"] for r in rows]
    carry = np.array([axis_error(p, r["refs"]) for p, r in zip(poles, rows)])

    def score(mode):
        predictions = [None if sample == "lq" and not r["eligible"] else r[mode] for r in rows]
        top, _, closest = np.array([errors(p, r["refs"]) for p, r in zip(predictions, rows)]).T
        both = np.array([p is not None and c is not None for p, c in zip(predictions, poles)])
        return top, both, {"top": np.median(top), "closest": np.median(closest)}, top - closest

    top, both, medians, _ = score("realistic")
    result = {"realistic_both": paired(top[both], carry[both])}
    if not extended:
        result["realistic"] = medians
        _, _, result["known"], known_excess = score("known")
        no_period, usable, result["no-period"], excess = score("no-period")
        result["excess_change"] = np.median(known_excess - excess)
        if sample == "fink":
            result["full"] = paired(top, carry)
            result["no-period_both"] = paired(no_period[usable], carry[usable])
        passing = both & [r["passing"] for r in rows]
        result["physical"] = paired(top[passing], carry[passing])
    if sample != "fink":
        flagged = np.array([r["flagged"] for r in rows])
        result["flagged"] = int(flagged.sum())
        keep = both & ~flagged
        result["without_flag"] = paired(top[keep], carry[keep])
    if sample == "lq":
        result["ecliptic"] = paired(top, [axis_error([0., 0., 1.], r["refs"]) for r in rows])
    # Use catalog latitudes at the strict 45-degree cutoff, as in the corrected audit.
    result["tail"] = paired(top, [90 - r["max_abs_beta"] for r in rows])
    return result


def gaia_scores(rows):
    result = {"n": len(rows)}
    for label, count in (("both", 2), ("listed", 1)):
        refs = [r["refs"][:count] for r in rows]
        carry = [axis_error(r["carry"], ref) for r, ref in zip(rows, refs)]
        top = [errors(r["realistic"], ref)[0] for r, ref in zip(rows, refs)]
        result[label] = paired(top, carry)
        if label == "both":
            result["realistic"] = median(top)
            result["no-period"] = median(errors(r["no-period"], r["refs"])[0] for r in rows)
    return result


def realistic(view):
    if not view["usable"]:
        return None
    # A failed candidate stays failed. Only an empty search gets the fallback.
    return view["own"] if view["has_period"] else view["no-period"]


def dr4_scores(rows):
    mask = np.array([r["gaia"][0] is not None for r in rows])
    solved = [r for r, ok in zip(rows, mask) if ok]
    two = np.array([r["gaia"][1] is not None for r in solved])
    top, top_two, _ = np.array([errors(realistic(r["dr4"]), r["refs"]) for r in rows]).T
    first, best = top[mask], top_two[mask]
    gaia = [axis_error(r["gaia"][0], r["refs"]) for r in solved]
    either = np.minimum(gaia, [axis_error(r["gaia"][1], r["refs"]) for r in solved])
    result = {
        "GaiaSolutionOne": paired(first, gaia),
        "GaiaBestOfTwo": paired(best, either),
        "Carry": paired(top, [axis_error(r["carry"], r["refs"]) for r in rows]),
        "VsDrThree": paired(top, [errors(realistic(r["dr3"]), r["refs"])[0] for r in rows]),
        "own": paired([errors(r["dr4"]["own"], r["refs"])[0] for r in solved], gaia),
        "matched": paired(np.where(two, best, first), either),
        "two_poles": paired(best[two], either[two]),
        "flagged": sum(r["flagged"] for r in solved),
    }
    for name, other in (("dr4", "dr3"), ("dr3", "dr4")):
        usable = [r for r in rows if r[name]["usable"]]
        result[name] = {"usable": len(usable), "only": sum(not r[other]["usable"] for r in usable),
                        "with_period": sum(r[name]["has_period"] for r in usable),
                        "no_period": sum(not r[name]["has_period"] for r in usable)}
    return result


def rescore():
    fink, lq = INPUTS[FINK], INPUTS[LQ]
    INPUTS[FINK] = survey_scores(fink, "fink")
    INPUTS[FINK]["all161"] = paired([errors(r["realistic"], r["refs"])[0] for r in fink],
                                    [axis_error(r["carry"], r["refs"]) for r in fink])
    INPUTS[LQ] = {**survey_scores(lq, "lq"), "extended": survey_scores(lq, "extended")}
    INPUTS[GAIA] = gaia_scores(INPUTS[GAIA])
    INPUTS[DENSE] = {mode: median(errors(r[mode], r["refs"])[2] for r in INPUTS[DENSE])
                     for mode in ("known", "own")}
    INPUTS[DR4] = dr4_scores(INPUTS[DR4])


def saved(path, pointer):
    value = INPUTS[path]
    for key in pointer[1:].split("/"):
        key = key.replace("~1", "/").replace("~0", "~")
        value = value[key] if isinstance(value, dict) else value[int(key)]
    return value


def add(macros, name, value, path, key, places=0):
    name = "M" + name
    if not re.fullmatch(r"M[A-Z][A-Za-z]+", name) or name in macros:
        raise ValueError(f"Invalid or duplicate macro name: {name}")
    number = format(value, f"z,.{places}f").replace(",", "{,}")
    if number.startswith("-"):
        number = rf"\ensuremath{{{number}}}"
    if path.startswith("predictions/"):
        key = "rescored " + key
    macros[name] = rf"\newcommand{{\{name}}}{{{number}}} % Source: inputs/{path}; key={key}"


def take(macros, name, path, pointer, places=0, scale=1):
    add(macros, name, saved(path, pointer) * scale, path, pointer, places)


def pair(macros, name, path, pointer, places=2, stat="median", ci="median_ci", n="n"):
    take(macros, name, path, f"{pointer}/{stat}", places)
    take(macros, name + "Lo", path, f"{pointer}/{ci}/0", places)
    take(macros, name + "Hi", path, f"{pointer}/{ci}/1", places)
    if n:
        take(macros, name + "N", path, f"{pointer}/{n}")


def data_and_training(macros):
    take(macros, "LambertCoefficient", SETTINGS, "/lambert_coefficient", 1)
    gates = f"{CALIB}/b2/tokens/gates.json"
    take(macros, "PoleTrainN", gates, "/train")
    take(macros, "PoleValidationN", gates, "/validation")
    calibration = f"{CALIB}/m-test/results.json"
    plain = "/confirm/arms/M-plain"
    take(macros, "CalibrationConfirmN", calibration, f"{plain}/n_fits")
    series = f"{plain}/by_series"
    take(macros, "CalibrationUsnoN", calibration, f"{series}/USNO_V/overall/n")
    largest = max(saved(calibration, series), key=lambda key: saved(
        calibration, f"{series}/{key}/overall/abs_median_mag"
    ))
    take(macros, "CalibrationLargestSeriesMedian", calibration,
         f"{series}/{largest}/overall/abs_median_mag", 3)
    take(macros, "HqN", f"{CALIB}/b2/rich/counts.json", "/counts/hq/frozen")
    external = f"{CALIB}/b2/external/manifest.json"
    for name, sample in (("Fink", "hq-ztf158"), ("Lq", "lq439"), ("LqExtended", "lq1113"),
                         ("GaiaReference", "gaia")):
        take(macros, name + "N", external, f"/counts/gr/{sample}/frozen")
    take(macros, "LqExtendedBothN", LQ, "/extended/realistic_both/n")
    take(macros, "BenchN", BENCH, "/agreeing")
    take(macros, "PeriodForbiddenOverlaps", f"{CALIB}/b5/rosters/counts.json", "/forbidden_overlaps")

    folds = f"{CALIB}/b2/cv/summary.json"
    held_out = saved(folds, "/held_out")
    take(macros, "CvMinHeldOutN", folds, f"/held_out/{held_out.index(min(held_out))}")
    take(macros, "CvMaxHeldOutN", folds, f"/held_out/{held_out.index(max(held_out))}")
    choice = f"{CALIB}/b3/choice/scores.json"
    take(macros, "MTwopValidationOracleMean", choice, "/models/M2p/oracle_mean_deg", 2)
    take(macros, "MThreeValidationOracleMean", choice, "/models/M3/oracle_mean_deg", 2)
    for suffix, key, places in (("", "mean_difference_deg", 2), ("Lo", "ci95_low_deg", 2),
                                ("Hi", "ci95_high_deg", 2), ("N", "n_objects", 0)):
        take(macros, "MThreeMinusMTwopMean" + suffix, choice, f"/m3_minus_m2p/{key}", places)


def thin_trusted():
    cutoff = INPUTS["typed.json"]["thresholds"]["thin"]
    return sum(p >= cutoff for p in INPUTS["older.json"]["thin"]["probabilities"])


def periods_and_poles(macros):
    budgets = f"{CALIB}/b5/picker/budgets.json"
    take(macros, "RichScreenPct", budgets, "/rich/S")
    take(macros, "ThinScreenPct", budgets, "/thin/S")
    take(macros, "PickerThinMissingPct", PERIOD_SCORES, "/figure_4/5/classes/NONE", 1,
         100 / saved(PERIOD_SCORES, "/figure_4/5/n"))
    take(macros, "DenseRelativeN", UNIFIED, "/F5/object_counts/relative")
    take(macros, "DenseBaselineExactN", PERIOD_SCORES, "/figure_4/0/classes/CORRECT")
    take(macros, "DenseRevisedExactN", PERIOD_SCORES, "/figure_4/1/classes/CORRECT")
    thin = INPUTS["older.json"]["thin"]
    add(macros, "OldThinAcceptedWrongPct", 100 * thin["wrong"] / (thin_trusted() - thin["trusted_unlabelled"]),
        "older.json", "/thin wrong / labelled trusted at typed.json#/thresholds/thin", 1)
    take(macros, "PickerRichScreenReuseN", f"{CALIB}/b5/rosters/counts.json", "/cutoff_budget_reuse")
    screens = f"{CALIB}/b5/screens/manifest.json"
    ztf = "/summary/screen_validation~1thin_validation"
    take(macros, "ZtfFineGridN", screens, f"{ztf}/fine")
    add(macros, "ZtfEmptyScreenN", saved(screens, f"{ztf}/fine") - saved(screens, f"{ztf}/coarse"),
        screens, f"{ztf}: fine minus coarse")
    for label, index in (("Dense", 1), ("PickerRich", 3), ("PickerThin", 5)):
        pointer = f"/figure_4/{index}"
        n = saved(PERIOD_SCORES, f"{pointer}/n")
        take(macros, label + "PeriodN", PERIOD_SCORES, f"{pointer}/n")
        for suffix, key in (("Exact", "CORRECT"), ("Wrong", "WRONG")):
            take(macros, label + suffix + "Pct", PERIOD_SCORES, f"{pointer}/classes/{key}", 1, 100 / n)
        if label == "Dense":
            classes = saved(PERIOD_SCORES, f"{pointer}/classes")
            add(macros, "DenseHalfDoublePct", 100 * (classes["HALF"] + classes["DOUBLE"]) / n,
                PERIOD_SCORES, f"{pointer}/classes; (HALF + DOUBLE) / n", 1)
        else:
            # The class counts are sparse: an absent class has zero members.
            classes = saved(PERIOD_SCORES, f"{pointer}/classes")
            add(macros, label + "HalfDoublePct", 100 * classes.get("HALF_OR_DOUBLE", 0) / n,
                PERIOD_SCORES, f"{pointer}/classes; HALF_OR_DOUBLE / n")
    for label, condition in (("HqSurvey", "all"), ("HqGaia", "Gaia")):
        base = f"/conditions/{condition}/realistic"
        for suffix, key in (("Exact", "exact"), ("HalfDouble", "half_or_double"), ("Wrong", "wrong")):
            take(macros, label + "Fourier" + suffix + "Pct", PERIOD_NEEDS,
                 f"{base}/raw_winner/fourier_gpu/{key}", 1, 100)

    holdout = f"{CALIB}/b7/dense-holdout/evaluation/results.json"
    base = "/calibration/all/targets/5%"
    counts = saved(holdout, base)
    wrong, n = counts["wrong"], counts["trusted"]
    interval = binomtest(wrong, n).proportion_ci(confidence_level=.95, method="exact")
    take(macros, "DenseAcceptedWrongTargetPct", holdout, f"{base}/target", 0, 100)
    add(macros, "DenseAcceptedWrongPct", 100 * wrong / n, holdout, f"{base} wrong / trusted", 1)
    for suffix, value in (("Lo", interval.low), ("Hi", interval.high)):
        add(macros, "DenseAcceptedWrong" + suffix, 100 * value, holdout, f"{base} exact 95% interval", 1)
    take(macros, "DenseAcceptedWrongN", holdout, f"{base}/wrong")
    take(macros, "DenseAcceptedWrongAcceptedN", holdout, f"{base}/trusted")

    gate = "/gate/6"
    add(macros, "GaiaLowGatePoints", int(gate.split("/")[-1]), PERIOD_NEEDS, gate)
    take(macros, "GaiaLowGateSearchedPct", PERIOD_NEEDS, f"{gate}/Gaia/searched", 1, 100)
    for suffix, key in (("Exact", "exact"), ("Wrong", "wrong")):
        take(macros, "GaiaLowGate" + suffix + "Pct", PERIOD_NEEDS,
             f"{gate}/Gaia/raw_winner/fourier_gpu/{key}", 1, 100)

    for name, sample in (("Fink", FINK), ("Lq", LQ)):
        for mode, key in (("Known", "known"), ("NoPeriod", "no-period"), ("Realistic", "realistic")):
            take(macros, name + mode + "Top", sample, f"/{key}/top", 2)
            take(macros, name + mode + "Closest", sample, f"/{key}/closest", 2)
    for mode in ("Known", "Own"):
        take(macros, f"HqDense{mode}Closest", DENSE, f"/{mode.lower()}", 2)
    take(macros, "GaiaReferenceNoPeriodTop", GAIA, "/no-period", 2)
    take(macros, "GaiaReferenceRealisticTop", GAIA, "/realistic", 2)

    oof = f"{M2P_RERUN}/cv/oof/overall.json"
    take(macros, "CvOofKnownTopMedian", oof, "/known", 2)
    take(macros, "CvOofN", oof, "/n")
    take(macros, "CvOofNoPeriodTopMedian", oof, "/no-period", 2)
    pair(macros, "CvFinkCarryBothMedian", f"{M2P_RERUN}/b4-cv/scores.json",
         "/both_successful/fink158~1gr~1realistic/comparisons/Carry")
    loso = f"{CALIB}/b4/loso/scores.json"
    pair(macros, "WithoutZtfCarryMedian", loso, "/cohorts/fink156~1gr~1realistic/paired/Carry")
    for name, cohort in (("Hq", "fink156"), ("Lq", "independent439")):
        pair(macros, f"WithoutZtf{name}Median", loso, f"/cohorts/{cohort}~1gr~1realistic/paired/C", n=None)
    take(macros, "WithoutZtfTolerance", SETTINGS, "/without_ztf_tolerance_deg")


def surveys_and_carry(macros):
    fink = "fink158~1gr~1realistic"
    pair(macros, "FinkShuffleMedian", UNIFIED, f"/cohorts/{fink}/comparisons/SHUF~1top")
    surveys = (("AtlasAlone", "ATLAS"), ("AllMinusAtlas", "all-minus-ATLAS"),
               ("AsasSnAlone", "ASASSN"), ("ZtfAlone", "ZTF"), ("GaiaAlone", "Gaia"),
               ("CatalinaAlone", "Catalina"), ("UsnoAlone", "USNO"), ("MtLemmonAlone", "MtLemmon"),
               ("PanStarrsAlone", "PanSTARRS"))
    for name, key in surveys:
        pair(macros, name + "Median", NEEDS, f"/conditions/{key}/realistic/paired/all", 1)
    for name, key in (("AtlasAlone", "ATLAS"), ("UsnoAlone", "USNO")):
        take(macros, name + "PeriodFoundPct", PERIOD_NEEDS,
             f"/conditions/{key}/realistic/period_found", 1, 100)
    take(macros, "PanStarrsAloneUsableN", NEEDS, "/conditions/PanSTARRS/realistic/usable_n")
    for label, years in (("One", 1), ("Two", 2), ("Three", 3), ("Five", 5)):
        base = f"/conditions/ATLAS-years-{years}"
        add(macros, f"Atlas{label}YearSpan", years, NEEDS, base)
        pair(macros, f"Atlas{label}YearMedian", NEEDS, f"{base}/realistic/paired/ATLAS", 1)

    pair(macros, "AtlasCapMaxMedian", NEEDS, "/conditions/ATLAS-cap-15/realistic/paired/ATLAS", 1)
    for index, (label, places) in enumerate((("Five", 0), ("Ten", 1), ("Fifteen", 1))):
        cap = saved(NEEDS, f"/caps/{index}")
        take(macros, f"AtlasCap{label}Points", NEEDS, f"/caps/{index}")
        take(macros, f"AtlasCap{label}PeriodFoundPct", PERIOD_NEEDS,
             f"/conditions/ATLAS-cap-{cap}/realistic/period_found", places, 100)
    take(macros, "AtlasDensityHighCapPoints", NEEDS, "/caps/3")
    take(macros, "AtlasDensityIntervalDays", SETTINGS, "/density_interval_days")
    for label, key in (("Usno", "USNO"), ("Catalina", "Catalina"), ("MtLemmon", "MtLemmon")):
        pair(macros, f"{label}MatchedDensityMedian", NEEDS, f"/cross_check/{key}/realistic", 1)

    pair(macros, "FinkCarryBothMedian", FINK, "/realistic_both")
    take(macros, "FinkCarryBothMean", FINK, "/realistic_both/mean", 2)
    for name, key in (("Win", "win_rate"), ("DelphiTail", "tail45_share"),
                      ("CarryTail", "baseline_tail45_share")):
        take(macros, f"FinkCarryBoth{name}Pct", FINK, f"/realistic_both/{key}", 1, 100)
    pair(macros, "FinkCarryNoPeriodMedian", FINK, "/no-period_both", n=None)
    pair(macros, "FinkCarryFullMedian", FINK, "/full")
    pair(macros, "LqCarryBothMedian", LQ, "/realistic_both")
    pair(macros, "LqEclipticMedian", LQ, "/ecliptic")
    take(macros, "LqEclipticGuessMedian", LQ, "/ecliptic/second_median", 2)
    for name, path, base, places in (("Lq", LQ, "", 2), ("LqExtended", LQ, "/extended", 1),
                                      ("Fink", FINK, "", 1)):
        tail = f"{base}/tail/tail45_difference"
        for suffix, key in (("", tail), ("Lo", tail + "_ci/1"), ("Hi", tail + "_ci/0")):
            take(macros, name + "EclipticTailReduction" + suffix, path, key, places, -100)
    pair(macros, "GaiaReferenceCarryMedian", GAIA, "/both", n=None)
    pair(macros, "GaiaListedCarryMedian", GAIA, "/listed", n=None)
    take(macros, "GaiaReferenceCarryMedianN", GAIA, "/n")
    take(macros, "CarryObliquity", SETTINGS, "/obliquity_deg", 7)
    take(macros, "CarryHeadlineStartsN", SETTINGS, "/headline_starts")
    take(macros, "CarryPooledStartsN", SETTINGS, "/pooled_starts")


def timings(macros):
    inference = Path(SEEDING).with_name("manifest.json").as_posix()
    cpu = saved(inference, "/inference_cpu_seconds")
    for name, stat in (("Mean", mean), ("Median", median)):
        add(macros, f"PoleInference{name}Cpu", stat(cpu), inference,
            f"{name.lower()}(inference_cpu_seconds)", 2)

    source = f"{CALIB}/b6/timings.json"
    cpu = INPUTS[source]
    add(macros, "BenchPeriodPickerMeanCpu", mean(row["network_picker"] + row["network_family"] for row in cpu),
        source, "mean(network_picker + network_family)", 2)
    add(macros, "BenchCoarseScreenMeanCpu", mean(row["screen"] for row in cpu), source, "mean(screen)", 2)

    survey = saved(PREPARATION, "/tasks")
    for name, method in (("Preparation", "cpu_seconds"), ("Fourier", "fourier_gpu"), ("Pdm", "pdm")):
        add(macros, f"HqSurvey{name}MeanCpu", mean(row[method] for row in survey),
            PREPARATION, f"mean(tasks[].{method})", 1)


def inversion_and_seeding(macros):
    pair(macros, "BenchShortcutCpuRatio", BENCH, "/raw_A_over_N", 3, stat="value", ci="ci95", n=None)
    pair(macros, "BenchSpeedup", CORRECTIONS, "/rivals/corrected/unrestricted/over_network",
         1, stat="value", ci="ci95")
    if saved(SAME_RANGE, "/summary/agree"):
        pair(macros, "BenchSameRangeSpeedup", SAME_RANGE, "/summary/low", 2, stat="value", ci="ci95")
        take(macros, "BenchSameRangeExactN", SAME_RANGE, "/summary/outcomes/accepted_exact")
        take(macros, "BenchSameRangeHighFillSpeedup", SAME_RANGE, "/summary/high/value", 2)
    for name, arm in (("Network", "N-lean"), ("Full", "S"), ("Shortcut", "A-lean")):
        take(macros, f"Bench{name}ExactN", BENCH, f"/arms/{arm}/accepted_exact")
    for name, base, places in (("Full", "/N_vs_S", 2), ("Shortcut", "/N_vs_A", 3)):
        take(macros, f"BenchVs{name}NetworkOnlyN", BENCH, f"{base}/N_only")
        take(macros, f"BenchVs{name}OtherOnlyN", BENCH, f"{base}/other_only")
        wins = saved(BENCH, f"{base}/N_only")
        n = wins + saved(BENCH, f"{base}/other_only")
        add(macros, f"BenchVs{name}P", binomtest(wins, n).pvalue, BENCH, f"{base} two-sided binomial", places)
    take(macros, "BenchZtfRemainingN", SETTINGS, "/ztf_remaining")
    earlier = "inversion-bench-20261127-02/bench-v3/results.json"
    take(macros, "OldZtfInversionN", earlier, "/regimes/thin/agreeing/n")
    take(macros, "OldZtfFallbackN", earlier, "/regimes/thin/agreeing/arms/N/fallback")

    take(macros, "SeedN", SEEDING, "/n")
    for index, label in enumerate(("First", "Second", "Third", "Fourth")):
        take(macros, f"Seed{label}Longitude", SETTINGS, f"/standard_longitude/{index}")
    take(macros, "SeedStandardLatitude", SETTINGS, "/standard_latitude")
    take(macros, "SeedWindowDegrees", SEEDING, "/window/degrees")
    take(macros, "SeedWindowCoveragePct", SEEDING, "/window/coverage", 1, 100)
    take(macros, "SeedGuidedGridStartsMean", SEEDING, "/arms/guided/grid_starts/mean", 1)
    grid_cpu, delphi_cpu = (f"/arms/{arm}/total_cpu_seconds" for arm in ("grid146", "delphi6"))
    add(macros, "SeedDelphiSpeedup", saved(SEEDING, grid_cpu) / saved(SEEDING, delphi_cpu),
        SEEDING, f"{grid_cpu} / {delphi_cpu}", 2)
    for name, arm in (("FullGrid", "grid146"), ("Delphi", "delphi6"), ("Standard", "standard6")):
        pointer = f"/arms/{arm}"
        add(macros, f"Seed{name}StartsN", int(re.search(r"\d+$", arm).group()), SEEDING, pointer)
        add(macros, f"Seed{name}MissPct", 100 * (1 - saved(SEEDING, f"{pointer}/within20")),
            SEEDING, f"{pointer}/within20; complement", 1)
    add(macros, "SeedGuidedMissPct", 100 * (1 - saved(SEEDING, "/arms/guided/within20")),
        SEEDING, "/arms/guided/within20; complement", 1)
    for name, pointer, stat, ci, places in (
        ("SeedGuidedSpeedup", "/primary/speedup", "ratio", "ci", 2),
        ("SeedGuidedMean", "/primary/accuracy", "mean", "mean_ci", 2),
        ("SeedDelphiVsGridMean", "/secondary/delphi6 minus grid146", "mean", "mean_ci", 2),
        ("SeedDelphiVsStandardMean", "/secondary/delphi6 minus standard6", "mean", "mean_ci", 2),
    ):
        pair(macros, name, SEEDING, pointer, places, stat, ci, n=None)
        take(macros, name + "N", SEEDING, "/n")
    take(macros, "SeedGuidedMedian", SEEDING, "/primary/accuracy/median")
    take(macros, "SeedGuidedMedianLo", SEEDING, "/primary/accuracy/median_ci/0", 2)
    take(macros, "SeedGuidedMedianHi", SEEDING, "/primary/accuracy/median_ci/1", 2)
    take(macros, "SeedGuidedMedianN", SEEDING, "/n")
    for index, name in enumerate(("Twenty", "Forty")):
        take(macros, f"SeedSweep{name}Degrees", SEEDING, f"/sweep_degrees/{index}")
    take(macros, "SeedSplitN", SEEDING, "/breakdowns/split/n")

    hump = f"{CALIB}/b5/diagnostics/results.json"
    for name, key in (("Dev", "development"), ("Rich", "simulation rich"), ("Thin", "simulation thin")):
        pointer = f"/checks/hump/{key}/primary"
        take(macros, f"Hump{name}N", hump, f"{pointer}/scored")
        for suffix, condition, places in (("OnePeak", "one_hump", 1), ("Original", "original", int(name != "Dev")),
                                          ("Control", "control", int(name != "Dev"))):
            take(macros, f"Hump{name}{suffix}Pct", hump,
                 f"{pointer}/conditions/{condition}/prefers_p_percent", places)


def future_surveys(macros):
    summary = f"{CALIB}/b7/lsst-poles/summary.json"
    floor = "/eligibility_changes/1/failure_reason"
    point_floor = re.fullmatch(r"No series with at least (\d+) rows", saved(summary, floor))
    add(macros, "LsstMinPointsPerFilter", int(point_floor.group(1)), summary, floor)
    replay = f"{M2P_RERUN}/lsst/summary.json"
    key = "/H14-lsst-2-n160-merged"
    add(macros, "LsstHFourteenTwoYearGainedN", sum(saved(replay, key)), replay, f"sum({key})")
    for span, index in (("Two", 4), ("Five", 5), ("Ten", 6)):
        key = f"/table_6/{index}/condition"
        add(macros, f"Lsst{span}Years", int(saved(PAPER_SCORES, key).split("-")[2]), PAPER_SCORES, key)
    for name, magnitude, table_index in (("HFourteen", 14, 4), ("HSixteen", 16, 8)):
        condition = f"H{magnitude}-lsst-2-n160-merged"
        take(macros, f"Lsst{name}SkippedN", summary, f"/cases/{condition}/skipped")
        for suffix, key in (("", "median_diff_deg"), ("Lo", "median_diff_low"), ("Hi", "median_diff_high")):
            take(macros, f"Lsst{name}TwoYearMedian" + suffix, LSST_SCORES, f"/{condition}/corrected/ten/{key}", 2)
        take(macros, f"Lsst{name}TwoYearOldUsableN", summary, f"/cases/{condition}/old_usable")
        take(macros, f"Lsst{name}TwoYearLostN", replay, f"/counts/two_year_floor/{magnitude}")
        take(macros, f"Lsst{name}TwoYearUsableN", LSST_SCORES, f"/{condition}/corrected/usable")
        key = f"/table_6/{table_index}/condition"
        add(macros, f"Lsst{name}Magnitude", int(saved(PAPER_SCORES, key).split("-")[0][1:]), PAPER_SCORES, key)
        for span, years, points in (("FiveYear", 5, 160), ("TenYearLow", 10, 160), ("TenYearHigh", 10, 260)):
            condition = f"H{magnitude}-lsst-{years}-n{points}-merged"
            base = f"/{condition}/corrected/ten"
            for suffix, key in (("", "median_diff_deg"), ("Lo", "median_diff_low"), ("Hi", "median_diff_high")):
                take(macros, f"Lsst{name}{span}Median" + suffix, LSST_SCORES, f"{base}/{key}", 2)
            take(macros, f"Lsst{name}{span}MedianN", LSST_SCORES, f"{base}/n")

    pair(macros, "DrFourGaiaSolutionOneMean", DR4, "/GaiaSolutionOne", stat="mean", ci="mean_ci", n=None)
    for name in ("GaiaSolutionOne", "GaiaBestOfTwo", "Carry", "VsDrThree"):
        pair(macros, f"DrFour{name}Median", DR4, f"/{name}")
    take(macros, "DrFourOwnGaiaSolutionOneMedian", DR4, "/own/median", 1)
    take(macros, "DrFourOwnGaiaSolutionOneMedianLo", DR4, "/own/median_ci/0", 2)
    take(macros, "DrFourOwnGaiaSolutionOneMedianHi", DR4, "/own/median_ci/1", 2)
    take(macros, "DrFourOwnGaiaSolutionOneMedianN", DR4, "/own/n")
    take(macros, "DrFourTwoPolesN", DR4, "/two_poles/n")
    take(macros, "DrFourFlaggedN", DR4, "/flagged")
    take(macros, "DrFourUsableN", DR4, "/dr4/usable")
    take(macros, "DrFourNoPeriodN", DR4, "/dr4/no_period")
    take(macros, "DrThreeUsableN", DR4, "/dr3/usable")
    take(macros, "DrThreeWithPeriodN", DR4, "/dr3/with_period")
    take(macros, "DrFourOnlyUsableN", DR4, "/dr4/only")
    take(macros, "DrThreeOnlyUsableN", DR4, "/dr3/only")


def later_checks(macros):
    checks = f"{RETRAINED}/scores.json"
    pair(macros, "RetrainedValidationMean", checks, "/validation/Known period", stat="mean", ci="mean_ci")
    pair(macros, "RetrainedLqExtendedMedian", checks, "/external/independent1113~1gr~1realistic")
    for name, cohort in (("Fink", "fink158"), ("LqExtended", "independent1113")):
        key = f"/both_successful/{cohort}~1gr~1realistic/comparisons/Carry"
        pair(macros, f"Retrained{name}CarryMedian", f"{RETRAINED}/b4/scores.json", key)
    pair(macros, "LqExtendedCarryBothMedian", LQ, "/extended/realistic_both")

    for name, index in (("LessReliable", 0), ("Reliable", 1)):
        pair(macros, f"DrFour{name}Median", GAIA_CATALOGS, f"/reliability/primary/{index}/Gaia/paired")
    pair(macros, "DrFourReliabilityChange", GAIA_CATALOGS, "/reliability/group_difference", n=None)
    pair(macros, "WidthEclipticMedian", GAIA_CATALOGS, "/width/main/0/width/paired")
    pair(macros, "WidthEclipticChange", GAIA_CATALOGS, "/width/main/0/change", n=None)
    pair(macros, "WidthGaiaMedian", GAIA_CATALOGS, "/width/main/7/width/paired")
    pair(macros, "WidthGaiaDamitMedian", GAIA_CATALOGS, "/width/main/7/DAMIT/paired", n=None)


def audit_fixes(macros):
    for name, key in (("ReplacedBlocks", "replaced_blocks"), ("ReplacedAsteroids", "replaced_asteroids"),
                      ("SpacecraftBlocks", "spacecraft_blocks"), ("SpacecraftAsteroids", "spacecraft_asteroids"),
                      ("UncheckedBlocks", "unchecked_blocks"), ("Blocks", "blocks")):
        take(macros, f"Dense{name}N", DENSE_GEOMETRY, f"/counts/{key}")
    counts = saved(DENSE_GEOMETRY, "/counts")
    add(macros, "DenseUncheckedPct", 100 * counts["unchecked_blocks"] / counts["blocks"],
        DENSE_GEOMETRY, "100 * /counts/unchecked_blocks / /counts/blocks")
    take(macros, "DenseLongBlocksN", CORRECTIONS, "/dense_blocks/over_30_days/blocks")
    take(macros, "DenseLongAsteroidsN", CORRECTIONS, "/dense_blocks/over_30_days/asteroids")
    take(macros, "DenseMixedKeptN", CORRECTIONS, "/dense_blocks/mixed_keep_offsets")
    for mode in ("Known", "Own"):
        base = f"/corrected_minus_printed/{mode.lower()}/closest3"
        take(macros, f"DenseMasked{mode}Closest", DENSE_GEOMETRY, f"{base}/F5/first_median", 2)
        paired = f"{base}/F5_minus_network/after"
        pair(macros, f"DenseMasked{mode}Median", DENSE_GEOMETRY, paired, 3)
        pair(macros, f"DenseMasked{mode}Mean", DENSE_GEOMETRY, paired, stat="mean", ci="mean_ci")

    for name, key in (("ShortcutExact", "shortcut_exact"), ("RestrictedExact", "restricted_exact"),
                      ("FullExact", "unrestricted_exact"), ("NetworkOnly", "network_only_vs_shortcut"),
                      ("OtherOnly", "shortcut_only_vs_network")):
        take(macros, f"BenchDoubled{name}N", CORRECTIONS, f"/doubling/added/{key}")
    added = saved(CORRECTIONS, "/doubling/added")
    wins = added["network_only_vs_shortcut"]
    n = wins + added["shortcut_only_vs_network"]
    add(macros, "BenchDoubledP", binomtest(wins, n).pvalue, CORRECTIONS, "/doubling/added two-sided binomial", 2)

    pair(macros, "DrFourMatchedMedian", DR4, "/matched")
    pair(macros, "DrFourTwoPoleMedian", DR4, "/two_poles")
    take(macros, "DrFourTransitsUsedMoreN", CORRECTIONS, "/gaia_dr4/transits/used_more")
    take(macros, "DrFourTransitsExtraMedian", CORRECTIONS, "/gaia_dr4/transits/used_minus_kept/median")
    for name, base in (("Lq", ""), ("LqExtended", "/extended")):
        take(macros, name + "FlagN", LQ, f"{base}/flagged")
        pair(macros, name + "WithoutFlagCarryMedian", LQ, f"{base}/without_flag")
    pair(macros, "ParentSurveyPeriodMean", CORRECTIONS, "/parent_choice/survey_period", stat="mean", ci="mean_ci")
    take(macros, "ParentSurveyPeriodError", CORRECTIONS, "/parent_choice/survey_period/standard_error", 2)
    pair(macros, "ParentAllMean", CORRECTIONS, "/parent_choice/printed", stat="mean", ci="mean_ci")
    pair(macros, "FinkAllMedian", FINK, "/all161")

    for name, key in (("EligibleBefore", "eligible_before"), ("EligibleAfter", "eligible_after"),
                      ("Gained", "gained"), ("Lost", "lost")):
        take(macros, f"CapTen{name}N", CORRECTIONS, f"/cap_ten/{key}")
    for survey in ("ZTF", "ATLAS"):
        base = f"/survey_pairs/{survey}+Gaia/both_retained/paired"
        for reference in ("all", survey, "Gaia"):
            name = f"{survey.title()}GaiaBoth{reference.title()}Median"
            pair(macros, name, CORRECTIONS, f"{base}/{reference}")
    take(macros, "ZtfGaiaBothPeriodFoundPct", CORRECTIONS,
         "/survey_pairs/ZTF+Gaia/both_retained/period_found/ZTF+Gaia", 1, 100)

    for name, side in (("Atlas", "saved"), ("AtlasClean", "corrected")):
        take(macros, name + "PointsN", ATLAS_SCORES, f"/{side}/ATLAS/points")
        for label, years, cap in (("OneYearVsCapTwo", 1, 2), ("TwoYearVsCapTwo", 2, 2),
                                  ("ThreeYearVsCapTwo", 3, 2), ("ThreeYearVsCapFive", 3, 5)):
            pair(macros, f"{name}{label}Median", ATLAS_SCORES,
                 f"/{side}/ATLAS-years-{years}/paired/ATLAS-cap-{cap}", 1, n=None)
    for label, years in (("One", 1), ("Two", 2), ("Three", 3), ("Five", 5)):
        pair(macros, f"AtlasClean{label}YearMedian", ATLAS_SCORES,
             f"/corrected/ATLAS-years-{years}/paired/ATLAS", 1, n=None)
    pair(macros, "AtlasCleanAloneMedian", ATLAS_SCORES, "/corrected/ATLAS/paired/all", 1, n=None)

    take(macros, "PeriodStoppingN", CORRECTIONS, "/stopping/n")
    take(macros, "PeriodStoppingSharedN", CORRECTIONS, "/stopping/shared")
    for split in ("Train", "Validation"):
        take(macros, f"ZtfCap{split}N", CORRECTIONS, f"/ztf_cap/{split.lower()}/n")
        take(macros, f"ZtfCap{split}AffectedN", CORRECTIONS, f"/ztf_cap/{split.lower()}/affected")
    take(macros, "RepeatedValidationPairsN", CORRECTIONS, "/repeated_pairs/validation_in_train")
    for name, key in (("Simulated", "simulated/train"), ("Observed", "observed/train"),
                      ("Calibration", "observed/calibration")):
        take(macros, f"Skipped{name}N", CORRECTIONS, f"/skipped_examples/{key}/skipped")
        take(macros, f"Skipped{name}TotalN", CORRECTIONS, f"/skipped_examples/{key}/n")

    for sample, name in (("HQ", "Fink"), ("LQ", "Lq")):
        take(macros, f"CarryNegative{sample.title()}N", CARRY_PHASE, f"/{sample}/negative/G1_or_G2/any_band")
        pair(macros, name + "CarryPhysicalMedian", FINK if sample == "HQ" else LQ, "/physical")
    take(macros, "CarryPhaseLow", CARRY_PHASE, "/G1_G2_bounds/0", 3)
    take(macros, "CarryPhaseHigh", CARRY_PHASE, "/G1_G2_bounds/1", 3)


def rich_counts():
    splits = INPUTS["older.json"]["rich_splits"].values()
    return {key: sum(group[key] for group in splits)
            for key in ("members", "missing", "trusted", "trusted_unlabelled", "wrong")}


def older_values():
    from delphi2.periods import load_weights
    from delphi2.search import MERGE_RELATIVE_TOLERANCE

    data = INPUTS["older.json"]
    rich = rich_counts()
    weights = {name: tensor.shape for name, tensor in load_weights().items()}
    embedding = weights["embed.4.weight"][0]
    pooled = weights["cell.0.weight"][1]
    values = {
        "PhaseFitStarts": np.prod([len(x) for x in data["starts"].values()]),
        "PeriodMergePct": f"{100 * MERGE_RELATIVE_TOLERANCE:g}",
        "WhyEncoderInputs": weights["embed.0.weight"][1],
        "WhyEncoderFirstWidth": weights["embed.0.weight"][0],
        "WhyEncoderSecondWidth": weights["embed.2.weight"][0],
        "WhyEmbeddingSize": embedding,
        "WhyPooledFeatures": pooled,
        "WhyCellHiddenWidth": weights["cell.0.weight"][0],
        "WhyCellOutputWidth": weights["cell.2.weight"][0],
        "WhySmoothingWidth": weights["neighbours.weight"][-1],
        "WhyNetworkHarmonics": f"{pooled / (2 * embedding):g}",
        "WhyTrialPoles": len(data["trial_poles"]),
        "NewUniTestAllOneSixOneN": INPUTS[FINK]["all161"]["n"],
        "NewUniTestCohortsIndependentFourThreeNineGrRealisticN": INPUTS[LQ]["ecliptic"]["n"],
        "PerDevFeatureN": len(data["features"]),
        "PerDevFoldN": len(data["folds"]),
        "PerHoldN": format(rich["members"], ",").replace(",", "{,}"),
        "PerHoldMissingN": rich["missing"],
        "PerHoldRichFiveWrong": f"{100 * rich['wrong'] / (rich['trusted'] - rich['trusted_unlabelled']):.1f}",
        "PerHoldDenseN": len(data["dense"]),
        "PerHoldDenseMatchedN": sum(r["matched"] for r in data["dense"]),
        "BenchFirstPickLimit": max(counts[0] for counts in data["pick_counts"]),
        "BenchExpandedPickLimit": max(counts[1] for counts in data["pick_counts"] if len(counts) > 1),
        "BenchEligibleBeforeCarryCut": data["no_carry_axis"] + data["views"],
    }
    # The first 11 starts are included in the 31-start grid. Later grids are cumulative.
    fits = 0
    for key, name in zip(sorted(data["levels"], key=int), ("ThreeOne", "NineOne", "TwoSevenOne"), strict=True):
        fits += int(key)
        if name != "ThreeOne":
            values["CarryFits" + name] = fits
        level = data["levels"][key]
        if level:
            values["CarryChanged" + name + "Pct"] = f"{100 * level['changed'] / level['n']:.2f}"
    return values


def common(values):
    """One printed value applies to every member of this group."""
    unique = set(values)
    if len(unique) != 1:
        raise SystemExit(f"Expected a common value, got {unique}")
    return unique.pop()


def typed_tables(old):
    rich = rich_counts()
    thin = old["thin"]
    unmatched = [r for r in old["dense"] if r["trusted"] and not r["matched"]]
    return {
        "distinct fits": common(level["n"] for level in old["levels"].values() if level),
        "rich unlabelled": rich["trusted_unlabelled"],
        "rich trusted": rich["trusted"],
        "rich wrong": rich["wrong"],
        "rich scored": rich["trusted"] - rich["trusted_unlabelled"],
        "thin trusted": thin_trusted(),
        "thin scored": thin_trusted() - thin["trusted_unlabelled"],
        "unmatched wrong": sum(r["outcome"] not in ("CORRECT", "HALF") for r in unmatched),
        "unmatched trusted": len(unmatched),
    }


def typed_values():
    data = INPUTS["typed.json"]
    old = INPUTS["older.json"]
    epochs = data["epochs"]
    folds = [len(group) for group in data["inversion_training"]]
    thin = set(data["validation_thin"])
    shared = data["shared_grid_ranks"]
    swaps = [order for order in shared if order != sorted(order)]
    grid = data["grid"]
    ends = [24 / row["endpoint"] for row in grid]
    accepted = [row for row in grid if row["period"] is not None]
    change = common(INPUTS[sample]["excess_change"] for sample in (FINK, LQ))
    example = data["example"]
    reference = 24 / example["period_hours"]
    rank = next(i for i, f in enumerate(example["picks_per_day"], 1)
                if abs(f - reference) <= example["step_per_day"])
    recoveries = [sum(any(.99 <= ratio <= 1.01 for ratio in picks) for picks in rows)
                  for rows in data["dense_ratios"].values()]
    return {
        "confirmation in train": data["confirmation_split"].count("T"),
        "confirmation in validation": data["confirmation_split"].count("V"),
        "ZTF-linked HQ": data["fink_membership"].count(False),
        "example reference rank": rank,
        "survey epochs min": min(epochs["survey"]),
        "survey epochs max": max(epochs["survey"]),
        "fine-tuning epochs": common(epochs["train"]),
        "full_sim epochs": len(epochs["full_sim"]),
        "full_fine epochs": len(epochs["full_fine"]),
        "ranking epochs": len(epochs["picker"]),
        "inversion per fold min": min(folds),
        "inversion per fold max": max(folds),
        "shared validation": len(thin.intersection(data["validation_rich"])),
        "reused ZTF": len(thin.intersection(data["budget_thin"])),
        "minimum replaced grid points": 3 - max(map(len, shared)),
        "rank swaps": len(swaps),
        "shared points in swap": common(map(len, swaps)),
        "change in excess error (deg)": f"{change:g}",
        "fine grid (%)": f"{median(100 * row['trials'] / row['size'] for row in grid):.2f}",
        "screen min (h)": f"{min(ends):.1f}",
        "screen max (h)": f"{max(ends):.1f}",
        "accepted above limit": sum(row["period"] > old["screen_limit_hours"] for row in accepted),
        "radius with unresolved mean (deg)": common(k for k, (lo, hi) in data["sweep"].items() if lo <= 0 <= hi),
        "unusable DR4": INPUTS[DR4]["Carry"]["n"] - INPUTS[DR4]["dr4"]["usable"],
        "USNO input": sum(before > 0 for before, after in data["usno"]),
        "USNO after_m1": sum(after > 0 for before, after in data["usno"]),
        "dense recoveries": common(recoveries),
        "accepted with alias": sum(row["alias_chi2"] is not None and row["alias_chi2"] <= row["cutoff"]
                                   for row in accepted),
        "g only fits": data["successful_bands"].count("g"),
        "r only fits": data["successful_bands"].count("r"),
        **typed_tables(old),
    }


def check_results():
    older = (EXPECTED / "older-macros.tex").read_bytes()
    typed = (EXPECTED / "typed-numbers.csv").read_bytes()
    values = older_values()
    constants = 0
    for line in older.decode().splitlines():
        if line.startswith("%"):
            continue
        if " % Constant: " in line:
            constants += 1
            continue
        definition = line.split(" % Recomputed: ")[0]
        name, expected = re.fullmatch(r"\\newcommand\{\\(\w+)\}\{(.+)\}", definition).groups()
        actual = str(values[name])
        if actual != expected:
            raise SystemExit(f"{name}: expected {expected}, got {actual}")

    results = typed_values()
    recomputed = sourced = 0
    for row in csv.DictReader(typed.decode().splitlines()):
        if row["calculation"] in ("Carried constant", "Sourced setting"):
            sourced += 1
            continue
        actual = str(results[row["result"]])
        if actual != row["value"]:
            raise SystemExit(f"{row['file:line']} {row['result']}: expected {row['value']}, got {actual}")
        recomputed += 1
    if hashlib.sha256(older + typed).hexdigest() != INVENTORY_SHA256:
        raise SystemExit("SHA-256 mismatch in older-macros.tex or typed-numbers.csv")
    return len(values), constants, recomputed, sourced


def check_macros(content):
    expected = (EXPECTED / "macros-m.tex").read_bytes()
    if content != expected:
        for line, (want, got) in enumerate(zip(expected.splitlines(), content.splitlines()), 1):
            if want != got:
                raise SystemExit(f"macros-m.tex:{line}: expected {want.decode()}, got {got.decode()}")
        raise SystemExit("macros-m.tex: different length or line endings")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="numbers deposit containing MANIFEST.sha256")
    parser.add_argument("--out", type=Path, required=True, help="output macros-m.tex file")
    args = parser.parse_args()
    INPUTS.update(verified_inputs(args.data))
    rescore()
    macros = {}
    data_and_training(macros)
    periods_and_poles(macros)
    surveys_and_carry(macros)
    timings(macros)
    inversion_and_seeding(macros)
    future_surveys(macros)
    later_checks(macros)
    audit_fixes(macros)
    header = ("% Generated by reproduce/make_numbers.py; do not edit.\n"
              "% Degrees have no unit; percentage values have no percent sign.\n")
    content = (header + "\n".join(macros.values()) + "\n").encode()
    check_macros(content)
    older, constants, typed, sourced = check_results()
    args.out.write_bytes(content)
    print(f"{len(macros)} macros regenerated and matched")
    print(f"{older + constants} older values, {older} recomputed and {constants} carried as constants")
    print(f"{typed + sourced} typed-in numbers, {typed} recomputed and {sourced} carried constants or settings")


if __name__ == "__main__":
    main()
