from __future__ import annotations

from dataclasses import replace
from typing import Any

from .config import NesyCVTConfig

MODEL_SIZE_PRESETS: dict[str, dict[str, Any]] = {
    "nano": {
        "dims": (48, 96, 192, 384),
        "depths": (2, 2, 4, 2),
        "num_heads": (0, 0, 6, 12),
        "drop_path_rate": 0.05,
        "layer_scale_init": 0.5,
        "concept_dim": 24,
    },
    "tiny": {
        "dims": (64, 128, 256, 512),
        "depths": (2, 2, 6, 2),
        "num_heads": (0, 0, 8, 16),
        "drop_path_rate": 0.10,
        "layer_scale_init": 0.5,
        "concept_dim": 32,
    },
    "small": {
        "dims": (80, 160, 320, 640),
        "depths": (2, 2, 8, 2),
        "num_heads": (0, 0, 10, 20),
        "drop_path_rate": 0.15,
        "layer_scale_init": 0.5,
        "concept_dim": 48,
    },
    "base": {
        "dims": (96, 192, 384, 768),
        "depths": (3, 3, 9, 3),
        "num_heads": (0, 0, 12, 24),
        "drop_path_rate": 0.20,
        "layer_scale_init": 0.1,
        "concept_dim": 64,
    },
    "large": {
        "dims": (128, 256, 512, 1024),
        "depths": (3, 3, 12, 3),
        "num_heads": (0, 0, 16, 32),
        "drop_path_rate": 0.30,
        "layer_scale_init": 0.05,
        "concept_dim": 64,
    },
    "xl": {
        "dims": (160, 320, 640, 1280),
        "depths": (3, 3, 15, 3),
        "num_heads": (0, 0, 20, 40),
        "drop_path_rate": 0.35,
        "layer_scale_init": 0.02,
        "concept_dim": 64,
    },
}

MODEL_NAMES = (
    "nesy_cvt",
    "nesy_cvt_nano",
    "nesy_cvt_tiny",
    "nesy_cvt_small",
    "nesy_cvt_base",
    "nesy_cvt_large",
    "nesy_cvt_xl",
    "nesy_cvt_no_fft",
    "nesy_cvt_no_transformer",
    "nesy_cvt_no_rope",
    "nesy_cvt_no_se",
    "nesy_cvt_no_multiscale_head",
    "nesy_cvt_no_symbolic",
    "nesy_cvt_linear_classifier",
    "resnet18_cifar",
    "mobilenet_v3_small",
    "densenet121_cifar",
    "convnext_tiny_cifar",
    "swin_t_cifar",
    "vit_tiny_patch4",
    "wide_resnet28x10_cifar",
)

ABLATION_OVERRIDES: dict[str, dict[str, Any]] = {
    "no_fft": {"use_spectral_mixer": False},
    "no_spectral": {"use_spectral_mixer": False},
    "no_transformer": {"use_transformer": False},
    "no_rope": {"use_rope": False},
    "no_se": {"use_se": False},
    "no_multiscale_head": {"use_multiscale_head": False},
    "no_symbolic": {"reasoning_mode": "none"},
    "linear_classifier": {"classifier_type": "linear"},
}


def get_ablation_config(base_config: NesyCVTConfig, ablation: str) -> NesyCVTConfig:
    """Return a clean single-factor ablation config for rigorous empirical evaluation."""
    if ablation not in ABLATION_OVERRIDES:
        raise ValueError(
            f"Unknown ablation {ablation!r}; choose from {', '.join(ABLATION_OVERRIDES)}"
        )
    return replace(base_config, **ABLATION_OVERRIDES[ablation])


def config_for_model(model_name: str, config: NesyCVTConfig) -> NesyCVTConfig:
    """Return the architecture config for a named benchmark variant."""
    size = model_name.removeprefix("nesy_cvt_")
    if size in MODEL_SIZE_PRESETS:
        stem_mode = "cifar" if config.image_size <= 64 else config.stem_mode
        overrides = dict(MODEL_SIZE_PRESETS[size])
        if config.reasoning_mode == "cifar100_taxonomy":
            overrides["concept_dim"] = 20
        return replace(config, model_size=size, stem_mode=stem_mode, **overrides)

    if size in ABLATION_OVERRIDES:
        base = config_for_model("nesy_cvt_tiny", config)
        return replace(base, **ABLATION_OVERRIDES[size])

    return config


def create_model(
    size: str = "tiny",
    *,
    num_classes: int = 1000,
    image_size: int = 224,
    stem_mode: str | None = None,
    reasoning_mode: str = "soft_logic",
    **config_overrides: Any,
):
    """Create a randomly initialized NeSy-CVT model using a size preset.

    Automatically selects ``stem_mode='cifar'`` when ``image_size <= 64`` unless
    explicitly overridden.
    """
    if size not in MODEL_SIZE_PRESETS:
        raise ValueError(
            f"Unknown model size {size!r}; choose from {', '.join(MODEL_SIZE_PRESETS)}"
        )

    from .model import NesyCVTForImageClassification

    resolved_stem = stem_mode or ("cifar" if image_size <= 64 else "standard")
    values: dict[str, Any] = {
        "model_size": size,
        "num_classes": num_classes,
        "image_size": image_size,
        "stem_mode": resolved_stem,
        "reasoning_mode": reasoning_mode,
        **MODEL_SIZE_PRESETS[size],
    }
    if reasoning_mode == "cifar100_taxonomy":
        values["concept_dim"] = 20
    values.update(config_overrides)
    if any(key in config_overrides for key in ("dims", "depths", "num_heads")):
        values["model_size"] = "custom"
    return NesyCVTForImageClassification(NesyCVTConfig(**values))


def nesy_cvt_nano(*, num_classes: int = 1000, image_size: int = 224, **config_overrides: Any):
    return create_model("nano", num_classes=num_classes, image_size=image_size, **config_overrides)


def nesy_cvt_tiny(*, num_classes: int = 1000, image_size: int = 224, **config_overrides: Any):
    return create_model("tiny", num_classes=num_classes, image_size=image_size, **config_overrides)


def nesy_cvt_small(*, num_classes: int = 1000, image_size: int = 224, **config_overrides: Any):
    return create_model("small", num_classes=num_classes, image_size=image_size, **config_overrides)


def nesy_cvt_base(*, num_classes: int = 1000, image_size: int = 224, **config_overrides: Any):
    return create_model("base", num_classes=num_classes, image_size=image_size, **config_overrides)


def nesy_cvt_large(*, num_classes: int = 1000, image_size: int = 224, **config_overrides: Any):
    return create_model("large", num_classes=num_classes, image_size=image_size, **config_overrides)


def nesy_cvt_xl(*, num_classes: int = 1000, image_size: int = 224, **config_overrides: Any):
    return create_model("xl", num_classes=num_classes, image_size=image_size, **config_overrides)


def load_pretrained(
    size: str = "tiny",
    *,
    repo_id: str = "evanmahmud/nesy-cvt",
    device: str | None = None,
    revision: str | None = None,
    token: str | None = None,
):
    """Load a trained Hub variant and return it in evaluation mode."""
    if size not in MODEL_SIZE_PRESETS:
        choices = ", ".join(MODEL_SIZE_PRESETS)
        raise ValueError(f"Unknown pretrained size {size!r}; choose one of: {choices}")

    from .model import NesyCVTForImageClassification

    model = NesyCVTForImageClassification.from_pretrained(
        repo_id,
        revision=revision,
        token=token,
        subfolder=size,
    )
    if device is not None:
        model = model.to(device)
    return model.eval()


def build_classifier(model_name: str, config: NesyCVTConfig):
    """Build NeSy-CVT or a torchvision reference model."""
    if model_name.startswith("nesy_cvt"):
        from .model import NesyCVTForImageClassification

        model_config = config_for_model(model_name, config)
        return NesyCVTForImageClassification(model_config)

    try:
        from torch import nn
        from torchvision import models
    except ModuleNotFoundError as exc:
        raise RuntimeError("Reference models require torchvision.") from exc

    if model_name == "resnet18_cifar":
        model = models.resnet18(weights=None, num_classes=config.num_classes)
        model.conv1 = nn.Conv2d(
            config.in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        model.maxpool = nn.Identity()
        return model

    if model_name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None, num_classes=config.num_classes)
        model.features[0][0].stride = (1, 1)
        return model

    if model_name == "densenet121_cifar":
        model = models.densenet121(weights=None, num_classes=config.num_classes)
        model.features.conv0 = nn.Conv2d(
            config.in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        model.features.pool0 = nn.Identity()
        return model

    if model_name == "convnext_tiny_cifar":
        return models.convnext_tiny(weights=None, num_classes=config.num_classes)

    if model_name == "swin_t_cifar":
        return models.swin_t(weights=None, num_classes=config.num_classes)

    if model_name == "vit_tiny_patch4":
        return models.VisionTransformer(
            image_size=config.image_size,
            patch_size=4,
            num_layers=6,
            num_heads=4,
            hidden_dim=128,
            mlp_dim=384,
            dropout=0.0,
            attention_dropout=0.0,
            num_classes=config.num_classes,
        )

    if model_name == "wide_resnet28x10_cifar":
        from .cifar_models import wide_resnet28x10_cifar

        return wide_resnet28x10_cifar(num_classes=config.num_classes)

    raise ValueError(f"Unknown model {model_name!r}; choose from {', '.join(MODEL_NAMES)}")
