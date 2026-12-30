"""Offline checks using only the packaged weights and a synthetic epoch."""

import pytest

from delphi2 import predict_axes
from delphi2.inference import _load_model, _models, _WEIGHTS

import numpy as np
import torch


def test_weights():
    models = _models()
    assert len(models) == 3
    assert all(not m.training and next(m.parameters()).device.type == "cpu" for m in models)
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1


def test_changed_byte(tmp_path):
    expected, name = (_WEIGHTS / "SHA256SUMS").read_text().splitlines()[0].split()
    data = bytearray((_WEIGHTS / name).read_bytes())
    data[len(data) // 2] ^= 1
    path = tmp_path / name
    path.write_bytes(data)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _load_model(path, expected)


def test_axes():
    observations = [
        {"time_jd": 2450000.0 + i / 24, "relative_brightness": brightness,
         "sun_asteroid_ecliptic_j2000_au": [2., 0., 0.],
         "observer_asteroid_ecliptic_j2000_au": [1., 0.2, 0.1]}
        for i, brightness in enumerate([1., 1.1, 1., 0.9])
    ]
    payload = {"epochs": [{"epoch_id": "one", "observations": observations}]}
    result = predict_axes(payload, 8.)
    assert result["status"] == "ok"
    assert np.shape(result["axes"]) == (3, 3)
    np.testing.assert_allclose(np.linalg.norm(result["axes"], axis=1), 1., rtol=0, atol=1e-6)
    assert len(result["scores"]) == 3
    assert result["scores"] == sorted(result["scores"], reverse=True)
