from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class NesyCVTConfig:
    """Configuration for NeSy-CVT (Neuro-Symbolic Convolutional Vision Transformer).

    Architecture overview:
    - 4-stage hierarchical pyramid (``standard`` 1/4→1/32 for 128–384px+ images, or
      ``cifar`` 1/1→1/8 for 32–64px images).
    - Large-kernel depthwise ConvNeXt + Squeeze-Excite stages paired with
      resolution-agnostic radial frequency-band 2D FFT spectral mixing.
    - 2D Rotary Position Embeddings (2D-RoPE) + Conditional Positional Encoding (CPE)
      + Flash/SDPA global self-attention in semantic stages (Stages 3 & 4).
    - Channel-first LayerNorm2d throughout (batch-size invariant), LayerScale, and DropPath.
    - Dataset-agnostic Neuro-Symbolic reasoning supporting ``soft_logic``, ``taxonomy``,
      ``cifar100_taxonomy``, ``attributes``, and ``none`` modes.
    """

    model_type: str = "nesy-cvt"
    model_size: str = "tiny"
    stem_mode: str = "standard"  # "standard" (4x downsampling) or "cifar" (1x downsampling)
    image_size: int = 224
    in_channels: int = 3
    num_classes: int = 1000

    # 4-stage hierarchical pyramid
    dims: tuple[int, int, int, int] = (64, 128, 256, 512)
    depths: tuple[int, int, int, int] = (2, 2, 6, 2)
    # 0 = Conv + Spectral stage; >0 = Hybrid Conv-CPE + 2D-RoPE Attention stage
    num_heads: tuple[int, int, int, int] = (0, 0, 8, 16)
    mlp_ratio: float = 4.0
    kernel_size: int = 7

    # Resolution-agnostic radial frequency-band SpectralMixer
    use_spectral_mixer: bool = True
    spectral_stages: tuple[bool, bool, bool, bool] = (True, True, True, False)
    spectral_num_bands: int = 8
    spectral_loss_weight: float = 0.005

    # Attention & regularization
    use_transformer: bool = True
    use_rope: bool = True
    use_se: bool = True
    dropout: float = 0.0
    drop_path_rate: float = 0.1
    layer_scale_init: float = 1e-2
    layer_norm_eps: float = 1e-6

    # Multi-scale pooling & neural classifier
    use_multiscale_head: bool = True
    classifier_type: str = "cosine"  # "cosine" or "linear"
    prototype_loss_weight: float = 0.05
    error_focus_gamma: float = 0.5
    hard_negative_margin: float = 0.15

    # Dataset-agnostic Neuro-Symbolic reasoning
    reasoning_mode: str = "soft_logic"  # "soft_logic", "taxonomy", "cifar100_taxonomy", "attributes", "none"
    concept_dim: int = 32
    concept_schema: str = "latent"  # "latent", "cifar100_coarse20", "taxonomy", "attributes"
    taxonomy_map: tuple[int, ...] | None = None
    taxonomy_rule_weight: float = 0.5
    taxonomy_consistency_weight: float = 0.1
    rule_sparsity_weight: float = 0.001
    concept_diversity_weight: float = 0.01
    concept_loss_weight: float = 0.1
    label_smoothing: float = 0.0

    @property
    def embed_dim(self) -> int:
        """Final stage channel width (kept for API compatibility)."""
        return self.dims[-1]

    @property
    def spectral_mixer_mode(self) -> str:
        """Descriptive spectral mixer mode string for metadata and model cards."""
        return "radial_bands" if self.use_spectral_mixer else "disabled"

    def __post_init__(self) -> None:
        if self.model_size not in {"nano", "tiny", "small", "base", "large", "xl", "custom"}:
            raise ValueError("model_size must be nano, tiny, small, base, large, xl, or custom")
        if self.stem_mode not in {"standard", "cifar"}:
            raise ValueError("stem_mode must be 'standard' or 'cifar'")
        if self.classifier_type not in {"cosine", "linear"}:
            raise ValueError("classifier_type must be 'cosine' or 'linear'")
        if self.reasoning_mode not in {
            "soft_logic",
            "taxonomy",
            "cifar100_taxonomy",
            "attributes",
            "none",
        }:
            raise ValueError(
                "reasoning_mode must be 'soft_logic', 'taxonomy', 'cifar100_taxonomy', "
                "'attributes', or 'none'"
            )

        for name, value in (
            ("image_size", self.image_size),
            ("in_channels", self.in_channels),
            ("num_classes", self.num_classes),
            ("kernel_size", self.kernel_size),
            ("spectral_num_bands", self.spectral_num_bands),
            ("concept_dim", self.concept_dim),
        ):
            if not isinstance(value, Integral) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")

        if self.image_size <= 0 or self.in_channels <= 0:
            raise ValueError("image_size and in_channels must be positive")
        if self.num_classes <= 1:
            raise ValueError("num_classes must be greater than 1")
        if self.kernel_size < 3 or self.kernel_size % 2 == 0:
            raise ValueError("kernel_size must be an odd integer >= 3")
        if self.spectral_num_bands < 2:
            raise ValueError("spectral_num_bands must be >= 2")
        if self.concept_dim <= 0:
            raise ValueError("concept_dim must be positive")

        if len(self.dims) != 4 or len(self.depths) != 4 or len(self.num_heads) != 4:
            raise ValueError("dims, depths, and num_heads must each have length 4")
        if len(self.spectral_stages) != 4:
            raise ValueError("spectral_stages must have length 4")
        if any(d <= 0 for d in self.dims):
            raise ValueError("all stage dims must be positive")
        if any(d <= 0 for d in self.depths):
            raise ValueError("all stage depths must be positive")
        for stage_idx, (dim, heads) in enumerate(zip(self.dims, self.num_heads)):
            if heads < 0:
                raise ValueError(f"stage {stage_idx} num_heads must be >= 0")
            if heads > 0 and dim % heads != 0:
                raise ValueError(f"stage {stage_idx} dim {dim} must be divisible by heads {heads}")
            if heads > 0 and (dim // heads) % 4 != 0:
                raise ValueError(
                    f"stage {stage_idx} head_dim ({dim // heads}) must be divisible by 4 for 2D-RoPE"
                )

        for name, value in (
            ("mlp_ratio", self.mlp_ratio),
            ("dropout", self.dropout),
            ("drop_path_rate", self.drop_path_rate),
            ("layer_scale_init", self.layer_scale_init),
            ("layer_norm_eps", self.layer_norm_eps),
            ("spectral_loss_weight", self.spectral_loss_weight),
            ("prototype_loss_weight", self.prototype_loss_weight),
            ("error_focus_gamma", self.error_focus_gamma),
            ("hard_negative_margin", self.hard_negative_margin),
            ("taxonomy_rule_weight", self.taxonomy_rule_weight),
            ("taxonomy_consistency_weight", self.taxonomy_consistency_weight),
            ("rule_sparsity_weight", self.rule_sparsity_weight),
            ("concept_diversity_weight", self.concept_diversity_weight),
            ("concept_loss_weight", self.concept_loss_weight),
            ("label_smoothing", self.label_smoothing),
        ):
            if not isinstance(value, Real) or isinstance(value, bool):
                raise TypeError(f"{name} must be a finite number")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")

        if self.mlp_ratio <= 0 or int(min(self.dims) * self.mlp_ratio) <= 0:
            raise ValueError("mlp_ratio must produce a positive hidden dimension")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not 0.0 <= self.drop_path_rate < 1.0:
            raise ValueError("drop_path_rate must be in [0, 1)")
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")
        if self.layer_norm_eps <= 0:
            raise ValueError("layer_norm_eps must be positive")

        if self.reasoning_mode == "cifar100_taxonomy":
            if self.num_classes != 100 or self.concept_dim != 20:
                raise ValueError("cifar100_taxonomy requires num_classes=100 and concept_dim=20")
            if self.concept_schema == "latent":
                object.__setattr__(self, "concept_schema", "cifar100_coarse20")
        elif self.reasoning_mode == "taxonomy":
            if self.taxonomy_map is None:
                raise ValueError("taxonomy_map is required when reasoning_mode='taxonomy'")
            if len(self.taxonomy_map) != self.num_classes:
                raise ValueError(
                    f"taxonomy_map length ({len(self.taxonomy_map)}) must equal num_classes ({self.num_classes})"
                )
            if any(c < 0 or c >= self.concept_dim for c in self.taxonomy_map):
                raise ValueError(
                    f"all taxonomy_map entries must be in [0, concept_dim={self.concept_dim})"
                )
            if self.concept_schema == "latent":
                object.__setattr__(self, "concept_schema", "taxonomy")
        elif self.reasoning_mode == "attributes" and self.concept_schema == "latent":
            object.__setattr__(self, "concept_schema", "attributes")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["dims"] = list(self.dims)
        data["depths"] = list(self.depths)
        data["num_heads"] = list(self.num_heads)
        data["spectral_stages"] = list(self.spectral_stages)
        if self.taxonomy_map is not None:
            data["taxonomy_map"] = list(self.taxonomy_map)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NesyCVTConfig:
        normalized = dict(data)
        for key in ("dims", "depths", "num_heads", "spectral_stages"):
            if key in normalized:
                normalized[key] = tuple(normalized[key])
        if normalized.get("taxonomy_map") is not None:
            normalized["taxonomy_map"] = tuple(normalized["taxonomy_map"])
        return cls(**normalized)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, value: str) -> NesyCVTConfig:
        return cls.from_dict(json.loads(value))

    def save_pretrained(self, path: str | Path) -> Path:
        output_dir = Path(path)
        output_dir.mkdir(parents=True, exist_ok=True)
        config_path = output_dir / "config.json"
        config_path.write_text(self.to_json() + "\n", encoding="utf-8")
        return config_path

    @classmethod
    def from_pretrained(cls, path: str | Path) -> NesyCVTConfig:
        config_path = Path(path)
        if config_path.is_dir():
            config_path = config_path / "config.json"
        return cls.from_json(config_path.read_text(encoding="utf-8"))
