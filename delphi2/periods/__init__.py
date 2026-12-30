"""Verified inputs for the Paper II period network."""

import hashlib
import io
import json
from pathlib import Path

import torch

_WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


def _checked(name):
    lines = (_WEIGHTS / "SHA256SUMS").read_text().splitlines()
    checksums = {filename: digest for digest, filename in (line.split() for line in lines)}
    data = (_WEIGHTS / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != checksums[name]:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return data


def load_weights():
    """Return the corrected network state on CPU."""
    data = _checked("corrected_net.pt")
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)["state"]


def load_budgets():
    """Percent of coarse Fourier cells kept for each survey regime."""
    saved = json.loads(_checked("budgets.json"))
    return {regime: saved[regime]["S"] for regime in ("rich", "thin")}
