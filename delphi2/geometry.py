"""Offline geometry from daily heliocentric ecliptic J2000 vectors."""

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

C_AU_PER_DAY = 173.1446326846693
OBLIQUITY = np.radians(23.4392911)


class Ephemeris:
    """Asteroid and Earth splines in TDB Julian days and astronomical units."""

    @classmethod
    def from_files(cls, asteroid_path, earth_path):
        """Read local daily vector JSON files with jd and xyz arrays."""
        asteroid = json.loads(Path(asteroid_path).read_bytes())
        earth = json.loads(Path(earth_path).read_bytes())
        # The Earth spline must use the same endpoints as the asteroid spline.
        dates = np.asarray(earth["jd"])
        lo, hi = asteroid["jd"][0], asteroid["jd"][-1]
        selected = (dates >= lo) & (dates <= hi)
        if selected.sum() < 4 or dates[selected][0] != lo or dates[selected][-1] != hi:
            raise ValueError("shared Earth ephemeris does not span this asteroid's daily grid")
        return cls.from_vectors(asteroid["jd"], asteroid["xyz"], dates[selected],
                                np.asarray(earth["xyz"])[selected])

    @classmethod
    def from_vectors(cls, asteroid_jd, asteroid_xyz, earth_jd, earth_xyz):
        """Construct without network requests, sharing an acquired Earth cache."""
        instance = cls.__new__(cls)
        for dates, vectors in ((asteroid_jd, asteroid_xyz), (earth_jd, earth_xyz)):
            dates, vectors = np.asarray(dates), np.asarray(vectors)
            if (dates.ndim != 1 or dates.size < 4 or vectors.shape != (dates.size, 3)
                    or not np.isfinite(dates).all() or not np.isfinite(vectors).all()
                    or not np.all(np.diff(dates) > 0)):
                raise ValueError("Ephemeris requires finite ordered dates and (N,3) vectors")
        instance.asteroid = CubicSpline(asteroid_jd, asteroid_xyz, extrapolate=False)
        instance.earth = CubicSpline(earth_jd, earth_xyz, extrapolate=False)
        return instance

    def geometry(self, t, observer_offset=None):
        """Return unit Sun/observer vectors, distances, phase, and emission JD."""
        t = np.asarray(t, dtype=float)
        observer = self.earth(t)
        if observer_offset is not None:
            observer = observer + observer_offset
        emission = t.copy()
        for _ in range(4):
            delta = np.linalg.norm(observer - self.asteroid(emission), axis=1)
            emission = t - delta / C_AU_PER_DAY
        r_ast = self.asteroid(emission)
        to_sun, to_obs = -r_ast, observer - r_ast
        r = np.linalg.norm(to_sun, axis=1)
        delta = np.linalg.norm(to_obs, axis=1)
        sun_u, obs_u = to_sun / r[:, None], to_obs / delta[:, None]
        alpha = np.arccos(np.clip(np.sum(sun_u * obs_u, axis=1), -1, 1))
        return sun_u, obs_u, r, delta, alpha, emission


def equatorial_to_ecliptic(xyz):
    xyz = np.asarray(xyz, dtype=float)
    c, s = np.cos(OBLIQUITY), np.sin(OBLIQUITY)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    return np.stack([x, c * y + s * z, -s * y + c * z], axis=-1)
