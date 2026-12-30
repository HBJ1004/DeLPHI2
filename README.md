# DeLPHI Paper II

DeLPHI uses changes in an asteroid's brightness to suggest **three spin axes
in descending score order**. The first is the paper's first estimate. Test
all three as alternatives in lightcurve inversion. Each axis represents both
ends, so the spin direction remains unknown. Scores are not probabilities.

A separate command ranks periods to try in lightcurve inversion. It does
not confirm a rotation period or fit an asteroid shape.

## Install and run

Clone this repository (`git clone https://github.com/HBJ1004/DeLPHI2`). In a fresh Python 3.12 environment, install
[PyTorch for CPU](https://pytorch.org/get-started/previous-versions/#v251) and the package from the repository folder. Both commands run offline on one CPU thread.

```sh
python -m pip install -c constraints.txt torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints.txt .
```

### Estimate axes

```sh
delphi2 examples/fink_30.csv --vectors examples/asteroid_30.json examples/earth.json --search
```

`--search` pools axes across candidate periods. It first selects axes at least
15° apart, then fills any remaining slots by score without enforcing that
separation. If it finds no period, it runs without one. If all candidates
fail, it reports failure. Replace
`--search` with `--period HOURS` for a known period or `--no-period` to
skip the search.

The JSON gives unit vectors, ecliptic J2000 longitude and latitude in degrees,
and scores. In `examples/`, asteroid 5 shows the fallback and asteroid 2
has too few observations.

### Rank trial periods

```sh
delphi2 periods examples/fink_30.csv --asteroid-id mpc:30 --vectors examples/asteroid_30.json examples/earth.json
```

The JSON lists periods in hours and frequencies in cycles per day, highest
score first. Compare both commands with the `*.expected.json` files in `examples/`.

For ZTF alone, `periods` requires `--asteroid-id`. The ID sets a limit of
150 to 600 observations before calibration and determines which rows to
keep. Use `mpc:` followed by the asteroid number
and keep catalogue row order to repeat the paper's selection. For other
inputs, at least two survey/filter series must survive calibration and
season grouping. `--budget` changes the percentage of frequency cells kept
in the initial search.

## Your observations

Use one CSV per asteroid with at least 20 observations in one survey and filter.

| Column | Value |
| --- | --- |
| `source_jd` | Mid-exposure Julian date in days at reception, before light-time correction |
| `source_time_scale` | Time scale of that date, such as `utc`, `tdb` or `tcb` |
| `magnitude` | Apparent magnitude |
| `survey` | Survey and filter label, such as `ZTF_g` or `ZTF_r` |
| `transit_id` | Required for each `Gaia_G` detector row |
| `x_gaia_geocentric,y_gaia_geocentric,z_gaia_geocentric` | Optional Gaia position relative to Earth in equatorial coordinates, in astronomical units |

For Gaia, use `Gaia_G` and keep all detector rows in each transit, including
blank magnitudes. DeLPHI averages the times and offsets and takes the first
available magnitude. The 20-observation minimum counts transits with a
magnitude. With `--vectors`, supply all three offset columns to use Gaia's
position. Omitting them places the observer at Earth's centre. To retain
Gaia's time precision, add 2455197.5 to the catalogue `epoch` using decimal
arithmetic and write the full sum in `source_jd` with scale `tcb`.

`periods` requires both daily files and survey labels from `BANDS` in
`delphi2/periods/views.py`. For axes you can replace `--vectors` with CSV
columns `sun_x,sun_y,sun_z,observer_x,observer_y,observer_z`. Give ecliptic
J2000 vectors from the asteroid at emission to the Sun and to the observer
at reception, in astronomical units. Keep their lengths.

### Daily positions for an Earth observer

In [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/app.html#/), request
[vector tables](https://ssd-api.jpl.nasa.gov/doc/horizons.html) for the
asteroid and Earth (399) separately. Choose the Sun as origin (heliocentric),
ecliptic J2000 positions, no light-time correction, units `AU-D` and matching 1-day steps
in TDB. Include at least four dates spanning the observations and light travel time.

Convert each table to JSON like `examples/earth.json`. Put increasing Julian
dates in `jd` and matching `[X, Y, Z]` positions in astronomical units in
`xyz`. Pass the asteroid file first.

### Dense DAMIT lightcurves

For a DAMIT `lc.txt` file, supply the daily positions to `dense_view` in Python.

```python
from delphi2 import Ephemeris, dense_view

grid = Ephemeris.from_files("asteroid.json", "earth.json")
view = dense_view("lc.txt", object_id="my-asteroid", ephemeris=grid)
```

If either direction differs by more than 1° anywhere in a retained block,
DeLPHI recomputes both directions for the whole block. It keeps likely
spacecraft observations when the Sun agrees, the inferred observer stays
more than 0.5 au from Earth and the block starts on or after JD 2454898.
The summary lists `replaced` and `unchecked` block IDs. For multiple date
ranges, pass a list of grids. DeLPHI uses the first grid that covers the
entire block and never extrapolates. With no grid or incomplete coverage
it keeps the stored directions.

## Rebuild inputs or check the numbers

Download the data record ([doi:10.5281/zenodo.25784206](https://doi.org/10.5281/zenodo.25784206)) and put the
folders you need beside this folder. To verify the files before
installation, run `sha256sum -c SHA256SUMS` in each downloaded folder.

- For [observation tables](../paper2-v1.0.0-tables/README.md), read public
  downloads from Fink (ZTF), AstDyS, ATLAS, ASAS-SN, Gaia or DAMIT with
  `delphi2.rebuild.public_rows`. Use `delphi2.rebuild.apply_tables` to
  restore the selected observations and corrections.
- To regenerate and check the paper's numbers from [saved predictions and scores](../paper2-v1.0.0-numbers/README.md), run

```sh
python reproduce/make_numbers.py --data ../paper2-v1.0.0-numbers --out macros-m.tex
```

We omit training code, simulation data and inversion code because these
tasks use trained models and saved results. We do not redistribute survey
photometry, except in the three examples.

The examples contain public Zwicky Transient Facility (ZTF) alert photometry
obtained through the Fink broker. If you use them, please acknowledge ZTF as
requested by [IRSA](https://irsa.ipac.caltech.edu/data/ZTF/docs/releases/dr03/src/dr03.html)
(Masci et al. 2019, PASP 131, 018003) and Fink as requested at
[fink-broker.org/cite](https://fink-broker.org/cite) (Möller et al. 2021, MNRAS 501, 3272).

The code uses the [MIT licence](LICENSE).

- **Paper** Jo, H., Ishiguro, M., & Lee, H.-j., DeLPHI II: Fast Spin-Axis Estimates for Survey
  Asteroids, With or Without a Known Period (in preparation)
- **Software DOI** [10.5281/zenodo.25784204](https://doi.org/10.5281/zenodo.25784204)
- **Data DOI** [10.5281/zenodo.25784206](https://doi.org/10.5281/zenodo.25784206) (observation tables and number inputs)
- **Contact** open an issue at https://github.com/HBJ1004/DeLPHI2/issues
