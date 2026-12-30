"""Run the installed command on the three Fink examples."""

import subprocess
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("number", [2, 5, 30])
def test_search(number):
    result = subprocess.run(
        ["delphi2", f"fink_{number}.csv", "--vectors", f"asteroid_{number}.json",
         "earth.json", "--search"],
        cwd=EXAMPLES, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == (EXAMPLES / f"fink_{number}.expected.json").read_text()


def test_periods():
    result = subprocess.run(
        ["delphi2", "periods", "fink_30.csv", "--asteroid-id", "mpc:30",
         "--vectors", "asteroid_30.json", "earth.json"],
        cwd=EXAMPLES, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == (EXAMPLES / "fink_30.periods.expected.json").read_text()


def test_ztf_cap_id(monkeypatch, capsys):
    from delphi2 import cli

    monkeypatch.chdir(EXAMPLES)
    monkeypatch.setattr("sys.argv", ["delphi2", "periods", "fink_2.csv", "--vectors",
                                    "asteroid_2.json", "earth.json"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert "--asteroid-id" in capsys.readouterr().err


def test_gaia_requires_transit():
    from delphi2 import cli

    with pytest.raises(ValueError, match="transit_id for Gaia"):
        cli.read_row(dict(survey="Gaia_G", source_time_scale="tcb", source_jd="2459000"), 2, True)


def test_offline_mixed_dates(monkeypatch):
    from astropy.time import Time
    from astropy.utils import iers
    from delphi2 import cli, prepare

    rows = cli.read_rows(EXAMPLES / "fink_2.csv", True)
    ephemeris = cli.Ephemeris.from_files(EXAMPLES / "asteroid_2.json", EXAMPLES / "earth.json")
    scales = []

    def offline_time(dates, format, scale):
        assert not iers.conf.auto_download
        scales.append(scale)
        return Time(dates, format=format, scale=scale)

    monkeypatch.setattr(prepare, "Time", offline_time)
    rows[-1]["source_time_scale"] = "tdb"
    with iers.conf.set_temp("auto_download", True):
        assert cli.capped_ztf(rows, "mpc:2", ephemeris) == rows
    assert sorted(scales) == ["tdb", "utc"]


def test_missing_geometry():
    result = subprocess.run(["delphi2", "fink_5.csv", "--no-period"],
                            cwd=EXAMPLES, capture_output=True, text=True)
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr == "Missing CSV column 'sun_x'.\n"
