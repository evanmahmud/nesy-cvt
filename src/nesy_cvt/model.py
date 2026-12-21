from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except ModuleNotFoundError as exc:  # pragma: no cover - exercised only without torch installed.
    raise ModuleNotFoundError(
        "PyTorch is required for nesy_cvt.model. Install with `pip install nesy-cvt[train]` "
        "or install torch from https://pytorch.org/."
    ) from exc

from .config import NesyCVTConfig
from .layers import (
    ConvNeXtBlock,
    DownsampleLayer,
    HybridAttentionBlock,
    OverlappingStem,
    SaliencyAttentionPool2d,
    SpectralMixer,
)
from .symbolic import CosinePrototypeClassifier, SymbolicConceptReasoner

__all__ = [
    "CosinePrototypeClassifier",
    "NesyCVTForImageClassification",
    "NesyCVTOutput",
    "NesyCVTStage",
    "SpectralMixer",
    "SymbolicConceptReasoner",
]


@dataclass
class NesyCVTOutput:
    logits: torch.Tensor
    concept_logits: torch.Tensor
    features: torch.Tensor
    loss: torch.Tensor | None = None
    loss_components: dict[str, torch.Tensor] | None = None
    reasoning_trace: dict[str, torch.Tensor] | None = None
    feature_maps: list[torch.Tensor] | None = None
    saliency_map: torch.Tensor | None = None


class NesyCVTStage(nn.Module):
    """One hierarchical stage of NeSy-CVT."""

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        depth: int,
        num_heads: int,
        downsample: bool,
        use_spectral: bool,
        config: NesyCVTConfig,
        drop_path_rates: list[float],
    ):
        super().__init__()
        self.downsample = (
            DownsampleLayer(in_dim, out_dim, layer_norm_eps=config.layer_norm_eps)
            if downsample
            else nn.Identity()
        )
        self.spectral_mixer = (
            SpectralMixer(out_dim, num_bands=config.spectral_num_bands)
            if (use_spectral and config.use_spectral_mixer)
            else None
        )

        blocks: list[nn.Module] = []
        for idx in range(depth):
            dp = drop_path_rates[idx]
            if num_heads > 0 and config.use_transformer:
                blocks.append(
                    HybridAttentionBlock(
                        out_dim,
                        num_heads,
                        mlp_ratio=config.mlp_ratio,
                        use_rope=config.use_rope,
                        dropout=config.dropout,
                        drop_path=dp,
                        layer_scale_init=config.layer_scale_init,
                        layer_norm_eps=config.layer_norm_eps,
                    )
                )
            else:
                blocks.append(
                    ConvNeXtBlock(
                        out_dim,
                        kernel_size=config.kernel_size,
                        mlp_ratio=config.mlp_ratio,
                        use_se=config.use_se,
                        dropout=config.dropout,
                        drop_path=dp,
                        layer_scale_init=config.layer_scale_init,
                        layer_norm_eps=config.layer_norm_eps,
                    )
                )
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.downsample(x)
        if self.spectral_mixer is not None:
            x, spectral_loss = self.spectral_mixer(x)
        else:
            spectral_loss = x.new_zeros(())
        for block in self.blocks:
            x = block(x)
        return x, spectral_loss


class NesyCVTForImageClassification(nn.Module):
    """NeSy-CVT: Hierarchical Conv + Radial-Spectral + 2D-RoPE Transformer + Neuro-Symbolic Head."""

    def __init__(self, config: NesyCVTConfig):
        super().__init__()
        self.config = config
        self.stem = OverlappingStem(
            config.in_channels,
            config.dims[0],
            stem_mode=config.stem_mode,
            layer_norm_eps=config.layer_norm_eps,
        )

        total_blocks = sum(config.depths)
        dpr = (
            torch.linspace(0.0, config.drop_path_rate, total_blocks).tolist()
            if total_blocks > 1
            else [0.0]
        )

        stages: list[NesyCVTStage] = []
        cursor = 0
        for stage_idx in range(4):
            depth = config.depths[stage_idx]
            in_dim = config.dims[0] if stage_idx == 0 else config.dims[stage_idx - 1]
            out_dim = config.dims[stage_idx]
            stages.append(
                NesyCVTStage(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    depth=depth,
                    num_heads=config.num_heads[stage_idx],
                    downsample=(stage_idx > 0),
                    use_spectral=config.spectral_stages[stage_idx],
                    config=config,
                    drop_path_rates=dpr[cursor : cursor + depth],
                )
            )
            cursor += depth
        self.stages = nn.ModuleList(stages)

        self.head_dim = (
            config.dims[2] + config.dims[3] if config.use_multiscale_head else config.dims[3]
        )
        self.fpn_top_proj = (
            nn.Conv2d(config.dims[3], config.dims[2], kernel_size=1)
            if config.use_multiscale_head
            else None
        )
        self.fpn_s2_proj = (
            nn.Sequential(
                nn.Conv2d(config.dims[1], config.dims[2], kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(config.dims[2]),
                nn.GELU(),
            )
            if config.use_multiscale_head
            else None
        )
        self.pool_s3 = (
            SaliencyAttentionPool2d(config.dims[2]) if config.use_multiscale_head else None
        )
        self.pool_s4 = SaliencyAttentionPool2d(config.dims[3])
        self.feature_norm = nn.LayerNorm(self.head_dim, eps=config.layer_norm_eps)
        self.head_dropout = (
            nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        )

        self._build_heads(
            num_classes=config.num_classes,
            reasoning_mode=config.reasoning_mode,
            concept_dim=config.concept_dim,
            taxonomy_map=config.taxonomy_map,
            taxonomy_rule_weight=config.taxonomy_rule_weight,
            classifier_type=config.classifier_type,
        )
        self._init_weights()

    @property
    def concept_head(self) -> nn.Linear | None:
        return self.reasoner.concept_head

    @property
    def fine_to_coarse(self) -> torch.Tensor | None:
        return getattr(self.reasoner, "fine_to_coarse", None)

    def _build_heads(
        self,
        *,
        num_classes: int,
        reasoning_mode: str,
        concept_dim: int,
        taxonomy_map: tuple[int, ...] | None,
        taxonomy_rule_weight: float,
        classifier_type: str,
    ) -> None:
        self.classifier: nn.Module = (
            CosinePrototypeClassifier(self.head_dim, num_classes)
            if classifier_type == "cosine"
            else nn.Linear(self.head_dim, num_classes)
        )
        self.aux_head = nn.Linear(self.config.dims[2], num_classes)
        self.reasoner = SymbolicConceptReasoner(
            self.head_dim,
            num_classes,
            mode=reasoning_mode,
            concept_dim=concept_dim,
            taxonomy_map=taxonomy_map,
            taxonomy_rule_weight=taxonomy_rule_weight,
        )

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def reset_classifier(
        self,
        num_classes: int,
        *,
        reasoning_mode: str | None = None,
        concept_dim: int | None = None,
        taxonomy_map: tuple[int, ...] | list[int] | None = None,
        classifier_type: str | None = None,
    ) -> None:
        """Cleanly adapt a pretrained NeSy-CVT backbone to any downstream dataset.

        Preserves all backbone weights while replacing only the classifier and
        Neuro-Symbolic reasoning head (no forward hooks or logit adapters needed).
        """
        new_mode = reasoning_mode or self.config.reasoning_mode
        new_concepts = concept_dim or self.config.concept_dim
        new_tax = (
            tuple(taxonomy_map)
            if taxonomy_map is not None
            else (None if new_mode not in {"taxonomy", "cifar100_taxonomy"} else self.config.taxonomy_map)
        )
        new_cls_type = classifier_type or self.config.classifier_type

        self.config = replace(
            self.config,
            num_classes=num_classes,
            reasoning_mode=new_mode,
            concept_dim=new_concepts,
            taxonomy_map=new_tax,
            classifier_type=new_cls_type,
        )
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        self._build_heads(
            num_classes=num_classes,
            reasoning_mode=new_mode,
            concept_dim=new_concepts,
            taxonomy_map=new_tax,
            taxonomy_rule_weight=self.config.taxonomy_rule_weight,
            classifier_type=new_cls_type,
        )
        self.classifier.to(device=device, dtype=dtype)
        self.aux_head.to(device=device, dtype=dtype)
        self.reasoner.to(device=device, dtype=dtype)

    def save_pretrained(self, path: str | Path) -> Path:
        output_dir = Path(path)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.config.save_pretrained(output_dir)
        torch.save(self.state_dict(), output_dir / "pytorch_model.bin")
        return output_dir

    @classmethod
    def from_pretrained(
        cls,
        model_path_or_repo_id: str | Path,
        *,
        revision: str | None = None,
        token: str | None = None,
        subfolder: str | None = None,
        map_location: str | torch.device = "cpu",
    ) -> NesyCVTForImageClassification:
        """Load a saved NeSy-CVT folder or a Hugging Face Hub repository."""
        model_dir = Path(model_path_or_repo_id)
        if not model_dir.is_dir():
            try:
                from huggingface_hub import snapshot_download
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "Loading from the Hugging Face Hub requires `pip install nesy-cvt[hub]`."
                ) from exc
            model_dir = Path(
                snapshot_download(
                    repo_id=str(model_path_or_repo_id),
                    revision=revision,
                    token=token,
                    allow_patterns=(
                        ["config.json", "pytorch_model.bin"]
                        if not subfolder
                        else [
                            f"{subfolder.strip('/')}/config.json",
                            f"{subfolder.strip('/')}/pytorch_model.bin",
                        ]
                    ),
                )
            )
        if subfolder:
            model_dir = model_dir / subfolder

        config_path = model_dir / "config.json"
        weights_path = model_dir / "pytorch_model.bin"
        if not config_path.is_file() or not weights_path.is_file():
            raise FileNotFoundError(
                f"Expected config.json and pytorch_model.bin in {model_dir}"
            )

        config = NesyCVTConfig.from_pretrained(model_dir)
        model = cls(config)
        state_dict = torch.load(weights_path, map_location=map_location, weights_only=True)
        model.load_state_dict(state_dict, strict=True)
        return model

    def _extract_backbone(
        self, pixel_values: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
        x = self.stem(pixel_values)
        feature_maps: list[torch.Tensor] = []
        spectral_loss = pixel_values.new_zeros(())
        for stage in self.stages:
            x, s_loss = stage(x)
            feature_maps.append(x)
            spectral_loss = spectral_loss + s_loss

        p4, sal4 = self.pool_s4(feature_maps[3])
        if self.config.use_multiscale_head and self.fpn_top_proj is not None and self.pool_s3 is not None:
            s3 = feature_maps[2]
            top_down = F.interpolate(self.fpn_top_proj(feature_maps[3]), size=s3.shape[-2:], mode="bilinear", align_corners=False)
            fused_s3 = s3 + top_down
            if self.fpn_s2_proj is not None:
                bottom_up = self.fpn_s2_proj(feature_maps[1])
                if bottom_up.shape[-2:] != s3.shape[-2:]:
                    bottom_up = F.interpolate(bottom_up, size=s3.shape[-2:], mode="bilinear", align_corners=False)
                fused_s3 = fused_s3 + bottom_up
            p3, sal3 = self.pool_s3(fused_s3)
            pooled = torch.cat((p3, p4), dim=-1)
            saliency_map = sal3
        else:
            pooled = p4
            saliency_map = sal4

        features = self.head_dropout(self.feature_norm(pooled))
        return features, feature_maps, spectral_loss, saliency_map

    def forward_features(
        self, pixel_values: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        """Extract pooled features, 4-stage pyramid feature maps, and spectral smoothness."""
        features, feature_maps, spectral_loss, _ = self._extract_backbone(pixel_values)
        return features, feature_maps, spectral_loss

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: torch.Tensor | None = None,
        concept_targets: torch.Tensor | None = None,
        *,
        return_feature_maps: bool = False,
    ) -> NesyCVTOutput:
        features, feature_maps, spectral_loss, saliency_map = self._extract_backbone(pixel_values)
        neural_logits = self.classifier(features)
        logits, concept_logits, trace = self.reasoner(features, neural_logits)

        loss: torch.Tensor | None = None
        components: dict[str, torch.Tensor] = {}

        if labels is not None:
            per_sample_ce = F.cross_entropy(
                logits,
                labels,
                label_smoothing=self.config.label_smoothing,
                reduction="none",
            )
            if self.config.error_focus_gamma > 0.0:
                with torch.no_grad():
                    probs = torch.softmax(logits.float(), dim=-1)
                    p_true = probs.gather(1, labels.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
                    error_weights = (1.0 - p_true).pow(self.config.error_focus_gamma)
                    error_weights = error_weights / error_weights.mean().clamp_min(1e-6)
                cls_loss = (per_sample_ce * error_weights.to(per_sample_ce.dtype)).mean()
            else:
                cls_loss = per_sample_ce.mean()
            components["classification"] = cls_loss
            components["spectral"] = spectral_loss
            loss = cls_loss + self.config.spectral_loss_weight * spectral_loss

            if self.training:
                s3_pool = feature_maps[2].mean(dim=(-2, -1))
                aux_logits = self.aux_head(s3_pool)
                aux_loss = F.cross_entropy(
                    aux_logits,
                    labels,
                    label_smoothing=self.config.label_smoothing,
                )
                components["aux_deep_supervision"] = aux_loss
                loss = loss + 0.25 * aux_loss

            if isinstance(self.classifier, CosinePrototypeClassifier):
                proto_loss = self.classifier.prototype_alignment_loss(
                    features,
                    labels,
                    hard_negative_margin=self.config.hard_negative_margin,
                )
                components["prototype"] = proto_loss
                loss = loss + self.config.prototype_loss_weight * proto_loss

            sym_loss, sym_components = self.reasoner.compute_auxiliary_losses(
                concept_logits=concept_logits,
                neural_logits=neural_logits,
                labels=labels,
                concept_targets=concept_targets,
                rule_sparsity_weight=self.config.rule_sparsity_weight,
                concept_diversity_weight=self.config.concept_diversity_weight,
                concept_loss_weight=self.config.concept_loss_weight,
                taxonomy_consistency_weight=self.config.taxonomy_consistency_weight,
            )
            components.update(sym_components)
            loss = loss + sym_loss

        return NesyCVTOutput(
            logits=logits,
            concept_logits=concept_logits,
            features=features,
            loss=loss,
            loss_components=components if labels is not None else None,
            reasoning_trace=trace,
            feature_maps=feature_maps if return_feature_maps else None,
            saliency_map=saliency_map,
        )
