"""Chunked score-grid evaluation and bounded candidate refinement."""

from __future__ import annotations

import hashlib
import io
import math
from functools import cache
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from .config import K3ScoreModelConfig
from .grid import AxialGrid, axial_healpix_grid, ensemble_score_grids, modes_from_score_grid
from .model import UnifiedScorer
from .tokens import K3TokenizationError, tokenize_unified


class K3InferenceError(ValueError):
    """Raised when deterministic K3 inference cannot produce finite axes."""


_INPUT_KEYS = (
    "phase_features",
    "phase_mask",
    "geometry_features",
    "epoch_features",
    "epoch_mask",
)


def _validated_inputs(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    missing = [key for key in _INPUT_KEYS if key not in inputs]
    if missing:
        raise K3InferenceError("missing scorer inputs: " + ", ".join(missing))
    values = {key: inputs[key] for key in _INPUT_KEYS}
    if not all(isinstance(value, torch.Tensor) for value in values.values()):
        raise K3InferenceError("all scorer inputs must be Torch tensors")
    batch_sizes = {value.shape[0] for value in values.values()}
    if len(batch_sizes) != 1:
        raise K3InferenceError("scorer input batch dimensions must align")
    return values


def score_axial_grid(
    model: UnifiedScorer,
    inputs: Mapping[str, torch.Tensor],
    *,
    grid: AxialGrid | None = None,
    chunk_size: int | None = None,
) -> np.ndarray:
    """Evaluate every unique axial HEALPix point in bounded memory."""
    values = _validated_inputs(inputs)
    selected_grid = axial_healpix_grid(model.config.nside) if grid is None else grid
    if selected_grid.nside != model.config.nside:
        raise K3InferenceError("model and axial grid nside differ")
    batch_size = next(iter(values.values())).shape[0]
    size = model.config.score_chunk_size if chunk_size is None else chunk_size
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise K3InferenceError("score chunk size must be a positive integer")
    device = next(model.parameters()).device
    if any(value.device != device for value in values.values()):
        raise K3InferenceError("model and scorer inputs must share one device")
    grid_tensor = torch.as_tensor(
        np.array(selected_grid.vectors, copy=True), dtype=values["phase_features"].dtype, device=device
    )
    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        phase_interactions, epoch_latent = model._encode_photometry(
            values["phase_features"],
            values["phase_mask"],
            values["epoch_features"],
            values["epoch_mask"],
        )
        for start in range(0, len(grid_tensor), size):
            candidates = grid_tensor[start : start + size].unsqueeze(0).expand(batch_size, -1, -1)
            chunks.append(
                model.score_encoded(
                    phase_interactions,
                    epoch_latent,
                    values["phase_mask"],
                    values["geometry_features"],
                    values["epoch_mask"],
                    candidates,
                ).scores.detach().cpu()
            )
    scores = torch.cat(chunks, dim=1).numpy().astype(np.float64, copy=False)
    if scores.shape != (batch_size, len(selected_grid.vectors)) or not np.all(np.isfinite(scores)):
        raise K3InferenceError("model produced an invalid axial score grid")
    return scores[0] if batch_size == 1 else scores


def _cap_axial_displacement(
    candidates: torch.Tensor, starts: torch.Tensor, maximum_radians: float
) -> torch.Tensor:
    aligned = torch.where(
        torch.sum(candidates * starts, dim=-1, keepdim=True) < 0,
        -candidates,
        candidates,
    )
    dot = torch.sum(aligned * starts, dim=-1, keepdim=True).clamp(-1.0, 1.0)
    angle = torch.acos(dot)
    tangent = aligned - dot * starts
    tangent = tangent / torch.clamp(torch.linalg.vector_norm(tangent, dim=-1, keepdim=True), min=1e-12)
    capped = math.cos(maximum_radians) * starts + math.sin(maximum_radians) * tangent
    return torch.where(angle > maximum_radians, capped, aligned)


def refine_ensemble_axes(
    models: Sequence[UnifiedScorer],
    inputs: Mapping[str, torch.Tensor],
    starts: np.ndarray | torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine K=3 axes against the arithmetic mean score of multiple models.

    The candidates remain shared throughout optimization.  In particular, this
    function never refines each model independently and never averages axes.
    """
    values = _validated_inputs(inputs)
    if len(models) < 2:
        raise K3InferenceError("ensemble refinement requires at least two models")
    config = models[0].config
    if any(model.config != config for model in models[1:]):
        raise K3InferenceError("ensemble models must have identical configurations")
    if next(iter(values.values())).shape[0] != 1:
        raise K3InferenceError("local refinement currently requires one object")

    devices = {next(model.parameters()).device for model in models}
    if len(devices) != 1:
        raise K3InferenceError("ensemble models must share one device")
    device = next(iter(devices))
    if any(value.device != device for value in values.values()):
        raise K3InferenceError("ensemble models and scorer inputs must share one device")

    dtype = values["phase_features"].dtype
    candidates = torch.as_tensor(starts, dtype=dtype, device=device)
    if candidates.shape != (config.candidate_count, 3) or not bool(torch.isfinite(candidates).all()):
        raise K3InferenceError("refinement starts must contain three finite axes")
    starts_tensor = F.normalize(candidates, dim=-1)
    candidates = starts_tensor.clone()
    maximum = math.radians(config.refinement_max_displacement_deg)

    encoded: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for model in models:
            encoded.append(
                model._encode_photometry(
                    values["phase_features"],
                    values["phase_mask"],
                    values["epoch_features"],
                    values["epoch_mask"],
                )
            )

    def mean_scores(candidate_axes: torch.Tensor) -> torch.Tensor:
        outputs = [
            model.score_encoded(
                phase_interactions,
                epoch_latent,
                values["phase_mask"],
                values["geometry_features"],
                values["epoch_mask"],
                candidate_axes.unsqueeze(0),
            ).scores[0]
            for model, (phase_interactions, epoch_latent) in zip(models, encoded, strict=True)
        ]
        return torch.stack(outputs, dim=0).mean(dim=0)

    for _ in range(config.refinement_steps):
        candidates = candidates.detach().requires_grad_(True)
        scores = mean_scores(candidates)
        gradient = torch.autograd.grad(scores.sum(), candidates, only_inputs=True)[0]
        if not bool(torch.isfinite(gradient).all()):
            raise K3InferenceError("ensemble candidate refinement produced non-finite gradients")
        tangent_gradient = gradient - torch.sum(gradient * candidates, dim=-1, keepdim=True) * candidates
        candidates = F.normalize(
            candidates + config.refinement_learning_rate * tangent_gradient, dim=-1
        )
        candidates = _cap_axial_displacement(candidates, starts_tensor, maximum)
        candidates = F.normalize(candidates, dim=-1)

    with torch.no_grad():
        final_scores = mean_scores(candidates)
    axes = candidates.detach().cpu().numpy().astype(np.float64, copy=False)
    scores = final_scores.detach().cpu().numpy().astype(np.float64, copy=False)
    if not np.all(np.isfinite(axes)) or not np.all(np.isfinite(scores)):
        raise K3InferenceError("ensemble candidate refinement did not return finite outputs")
    return axes, scores


_WEIGHTS = Path(__file__).with_name("weights")


def _load_model(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    # The original checkpoints also contain NumPy training state.
    saved = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    model = UnifiedScorer(K3ScoreModelConfig(**saved["model_config"]))
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.eval()


@cache
def _models():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    lines = (_WEIGHTS / "SHA256SUMS").read_text().splitlines()
    checksums = {name: digest for digest, name in (line.split() for line in lines)}
    return tuple(_load_model(_WEIGHTS / name, checksums[name])
                 for name in ("seed17.pt", "seed42.pt", "seed137.pt"))


def _predict_tokens(models, tokens):
    # One object, so there are no padded epochs or training targets.
    inputs = {key: torch.from_numpy(getattr(tokens, key).copy()[None]) for key in _INPUT_KEYS}
    maps = [score_axial_grid(model, inputs, chunk_size=1024)[None, :] for model in models]
    scores = ensemble_score_grids(maps)[0]
    modes = modes_from_score_grid(scores)
    starts = np.stack([mode.axis_xyz for mode in modes])
    axes, final_scores = refine_ensemble_axes(models, inputs, starts)
    if axes.shape != (3, 3) or final_scores.shape != (3,):
        raise ValueError("candidate extraction violated the three-candidate output contract")
    if not np.all(np.isfinite(axes)) or not np.all(np.isfinite(final_scores)):
        raise FloatingPointError("candidate extraction returned non-finite axes or scores")
    if not np.allclose(np.linalg.norm(axes, axis=1), 1.0, rtol=0, atol=1e-5):
        raise ValueError("candidate extraction returned nonunit axes")
    return {"status": "ok", "axes": axes.tolist(), "scores": final_scores.tolist()}


def _infer_payload(payload, period):
    if not payload["epochs"]:
        return {"status": "unusable_input", "reason": "no retained epochs"}
    try:
        tokens = tokenize_unified(payload, period)
        return _predict_tokens(_models(), tokens)
    except K3TokenizationError as error:
        return {"status": "unusable_input", "reason": str(error)}
    except (FloatingPointError, K3InferenceError) as error:
        if isinstance(error, K3InferenceError) and str(error) not in {
            "ensemble candidate refinement produced non-finite gradients",
            "ensemble candidate refinement did not return finite outputs",
        }:
            raise
        return {"status": "prediction_failed", "reason": str(error)}


def _pool_top3(results: list[dict]) -> dict:
    """Prefer axes at least 15 degrees apart, then fill gaps by score without a separation cut."""
    items = [(s, np.asarray(a)) for r in results if r.get("status") == "ok"
             for s, a in zip(r["scores"], r["axes"])]
    items.sort(key=lambda x: -x[0])
    chosen = []
    for score, axis in items:
        if all(math.degrees(math.acos(min(1.0, abs(float(axis @ c))))) >= 15 for _, c in chosen):
            chosen.append((score, axis))
        if len(chosen) == 3:
            break
    if not chosen:
        return {"status": "prediction_failed", "reason": "no successful saved own candidate"}
    # Amendment 3: refinement can move a period's own three modes closer than
    # 15 deg; fill any empty slot with the next-highest remaining axis.
    for score, axis in items:
        if len(chosen) == 3:
            break
        if not any(axis is c for _, c in chosen):
            chosen.append((score, axis))
    return {"status": "ok", "axes": [c.tolist() for _, c in chosen], "scores": [s for s, _ in chosen]}


def predict_axes(payload: dict, periods: float | list[float] | None = None) -> dict:
    """Predict three spin axes from a prepared payload with grouped epochs.

    Pass a known period in hours, a list of candidate periods in hours, or
    None or [] for period-free inference. A nonempty list never falls back.
    On success, axes are unit ecliptic J2000 vectors in descending score order.
    The first is the paper's first estimate. All three are alternatives to
    test in inversion. Pooling across periods prefers 15 degrees of separation
    but fills remaining slots by score without that restriction.
    Failures return a status and a reason.
    """
    if isinstance(periods, list) and periods:
        result = _pool_top3([_infer_payload(payload, period) for period in periods])
    else:
        result = _infer_payload(payload, None if periods == [] else periods)
    if result["status"] == "ok":
        order = sorted(range(3), key=result["scores"].__getitem__, reverse=True)
        for key in ("axes", "scores"):
            result[key] = [result[key][i] for i in order]
    return result
