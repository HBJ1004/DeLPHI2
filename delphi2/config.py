"""Fixed M2p tokenizer and model settings."""

import math
from dataclasses import dataclass


class K3ConfigError(ValueError):
    """Raised when a K3 configuration violates the locked contract."""


@dataclass(frozen=True)
class K3TokenizerConfig:
    phase_bins: int = 64
    fourier_harmonics: int = 8
    minimum_epoch_observations: int = 2

    def __post_init__(self) -> None:
        if self.phase_bins != 64:
            raise K3ConfigError("the locked tokenizer requires exactly 64 phase bins")
        if self.fourier_harmonics != 8:
            raise K3ConfigError("the locked tokenizer requires harmonics 1 through 8")
        if self.minimum_epoch_observations != 2:
            raise K3ConfigError("the locked tokenizer requires two observations per epoch")


@dataclass(frozen=True)
class K3ScoreModelConfig:
    """Architecture and deterministic inference grid for a K3 scorer."""

    phase_feature_count: int = 6
    epoch_feature_count: int = 22
    hidden_dim: int = 128
    convolution_blocks: int = 3
    set_encoder_layers: int = 2
    attention_heads: int = 4
    dropout: float = 0.1
    nside: int = 32
    candidate_count: int = 3
    score_chunk_size: int = 512
    nms_separation_deg: float = 15.0
    refinement_steps: int = 8
    refinement_learning_rate: float = 0.08
    refinement_max_displacement_deg: float = 5.0

    def __post_init__(self) -> None:
        integer_positive = (
            self.phase_feature_count,
            self.epoch_feature_count,
            self.hidden_dim,
            self.convolution_blocks,
            self.set_encoder_layers,
            self.attention_heads,
            self.nside,
            self.candidate_count,
            self.score_chunk_size,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in integer_positive):
            raise K3ConfigError("model dimensions must be positive integers")
        if self.hidden_dim % self.attention_heads:
            raise K3ConfigError("hidden_dim must be divisible by attention_heads")
        if self.nside != 32 or self.candidate_count != 3:
            raise K3ConfigError("the locked inference contract requires nside=32 and K=3")
        finite = (
            self.dropout,
            self.nms_separation_deg,
            self.refinement_learning_rate,
            self.refinement_max_displacement_deg,
        )
        if not all(math.isfinite(value) for value in finite):
            raise K3ConfigError("floating-point configuration values must be finite")
        if not 0 <= self.dropout < 1:
            raise K3ConfigError("dropout must lie in [0, 1)")
        if not 0 < self.nms_separation_deg < 90:
            raise K3ConfigError("NMS separation must lie in (0, 90) degrees")
        if self.refinement_steps != 8 or self.refinement_max_displacement_deg != 5.0:
            raise K3ConfigError("the locked refinement uses eight steps and a five-degree cap")
        if self.refinement_learning_rate <= 0:
            raise K3ConfigError("refinement learning rate must be positive")
