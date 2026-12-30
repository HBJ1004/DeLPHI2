"""Rank screened inversion trials with the Paper II period network."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import load_weights
from .screen import fine_grid, kept_trials, screen_arrays
from .views import BANDS, measurements


def _xyz(longitude: float, latitude: float) -> list[float]:
    lon, lat = math.radians(longitude), math.radians(latitude)
    return [math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)]


def trial_poles():
    # Preserve the picker's conversion to longitude and latitude and back.
    latitude = math.degrees(math.asin(1 / math.sqrt(3)))
    triplet = np.array([_xyz(lon, latitude) for lon in (0., 120., 240.)])
    even = np.vstack((triplet, -triplet))
    starts = [[math.degrees(math.atan2(y, x)) % 360, math.degrees(math.atan2(z, math.hypot(x, y)))]
              for x, y, z in even]
    return [_xyz(*p) for p in starts]


POLES = trial_poles()


def geometry(matrix):
    sun, eye = (a / np.linalg.norm(a, axis=1)[:, None] for a in (matrix[:, 2:5], matrix[:, 5:8]))
    return sun + eye, np.arccos(np.clip((sun * eye).sum(axis=1), -1, 1))


def longitude(bisector, pole):
    x, y, z = pole / np.linalg.norm(pole)
    lon = np.arctan2(y, x)
    east = np.array([-np.sin(lon), np.cos(lon), 0.])
    return np.arctan2(bisector @ east, bisector @ np.cross(east, [x, y, z]))


def geometry_rows(rows, matrix, bands):
    """Align the six geometric longitudes to the network observations."""
    times = matrix[:, 0] - matrix[:, 0].min()
    band_ids = np.array([BANDS.index(b) for b in bands])
    a = np.lexsort((times, band_ids))
    b = np.lexsort((rows[:, 0], rows[:, 3]))
    np.testing.assert_array_equal(band_ids[a], rows[b, 3])
    np.testing.assert_allclose(times[a], rows[b, 0], atol=1e-9, rtol=0)
    bisector, angle = geometry(matrix)
    np.testing.assert_allclose(angle[a], rows[b, 4], atol=1e-7, rtol=0)
    longitudes = np.column_stack([longitude(bisector, pole) for pole in POLES])
    return np.column_stack((rows, longitudes[a][np.argsort(b)]))


class CorrectedNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(4 + len(BANDS), 320), nn.ReLU(),
                                   nn.Linear(320, 320), nn.ReLU(), nn.Linear(320, 16))
        self.cell = nn.Sequential(nn.Linear(8 * 16, 32), nn.ReLU(), nn.Linear(32, 1))
        self.neighbours = nn.Conv1d(1, 1, 5, padding=2)

    def forward(self, curves, mask):
        scores = []
        for rows, grid in curves:
            times = rows[:, 0]
            band = F.one_hot(rows[:, 3].long(), len(BANDS))
            x = torch.cat((rows[:, :1] / 365.25, rows[:, 1:3], rows[:, 4:5], band), dim=1)
            embedding = self.embed(x.float())
            longitude = rows[:, 5:].T.float()[:, None, :]
            chunks = []
            for freq in grid.split(32):
                cycles = freq[:, None] * times
                phase = (2 * np.pi) * (cycles - cycles.round()).float() - longitude
                c, s = phase.cos(), phase.sin()
                c2, s2 = c*c - s*s, 2*c*s
                h = torch.stack((c, s, c2, s2, c2*c-s2*s, c2*s+s2*c,
                                 c2*c2-s2*s2, 2*c2*s2), dim=2)
                pooled = (h.flatten(0, 2) @ embedding / len(times)).reshape(len(longitude), len(freq), -1)
                chunks.append(self.cell(pooled).squeeze(-1))
            # Convolve genuine frequency neighbours at each pole before taking the best pole.
            cells = torch.cat(chunks, dim=1)
            scores.append(self.neighbours(cells[:, None, :]).squeeze(1).amax(dim=0))
        return torch.nn.utils.rnn.pad_sequence(scores, batch_first=True).masked_fill(~mask, -torch.inf)


def trial_inputs(rows, grid, indices):
    # The original convolution expects increasing frequency. Supply two genuine neighbours
    # on each side of every scored cell, including the endpoints of the reference window.
    padded = np.unique(np.clip(indices[:, None] + np.arange(-2, 3), 0, grid.count - 1))
    frequencies = 24 * (grid.start_frequency_per_hour - padded[::-1] * grid.step)
    positions = len(padded) - 1 - np.searchsorted(padded, indices)
    return (torch.from_numpy(rows), torch.from_numpy(frequencies)), torch.from_numpy(positions)


def batch_scores(model, inputs):
    curves, positions = zip(*inputs)
    lengths = torch.tensor([len(f) for _, f in curves])
    mask = torch.arange(int(lengths.max())) < lengths[:, None]
    logits = model(curves, mask)
    return [v[ix] for v, ix in zip(logits, positions, strict=True)]


@torch.inference_mode()
def rank_periods(payload, regime):
    """Rank up to ten trials from calibrated, separate survey series."""
    screen = screen_arrays(payload, regime)
    kept = kept_trials(screen, regime)
    if not len(kept):
        return []
    grid = fine_grid(screen["span"])
    freq = 24 * (grid.start_frequency_per_hour - np.arange(grid.count) * grid.step)
    matrix, bands = [], []
    for epoch in payload["epochs"]:
        for row in epoch["observations"]:
            matrix.append([row["time_jd"], row["relative_brightness"], *row["sun_asteroid_ecliptic_j2000_au"],
                           *row["observer_asteroid_ecliptic_j2000_au"]])
            bands.append(epoch["epoch_id"])
    rows = geometry_rows(measurements(payload), np.asarray(matrix), np.asarray(bands))

    torch.set_num_threads(1)
    model = CorrectedNet()
    model.load_state_dict(load_weights())
    model.eval()
    values, = batch_scores(model, [trial_inputs(rows, grid, kept)])
    logits = values.numpy()
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite CorrectedNet scores")
    order = np.argsort(-logits, kind="stable")[:10]
    picks = freq[kept[order]]
    return [dict(frequency_per_day=float(f), period_hours=float(24 / f), score=float(score))
            for f, score in zip(picks, logits[order], strict=True)]
