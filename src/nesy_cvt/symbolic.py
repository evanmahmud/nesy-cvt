from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


class CosinePrototypeClassifier(nn.Module):
    """Hybrid Linear + Sub-Center Cosine Prototype Classifier with bounded temperature.

    Combines an unconstrained linear head for rapid early-epoch class separation with
    ``num_sub_centers`` normalized cosine prototypes per class for tight multi-modal
    decision boundaries and calibrated margins.
    """

    def __init__(self, embed_dim: int, num_classes: int, num_sub_centers: int = 2):
        super().__init__()
        self.num_classes = num_classes
        self.num_sub_centers = num_sub_centers
        self.linear_head = nn.Linear(embed_dim, num_classes)
        self.prototypes = nn.Parameter(
            torch.randn(num_classes, num_sub_centers, embed_dim) * 0.02
        )
        self.logit_scale = nn.Parameter(torch.tensor(16.0))
        self.proto_weight = nn.Parameter(torch.tensor(0.5))

    def _class_similarities(self, features: torch.Tensor) -> torch.Tensor:
        f_norm = F.normalize(features, dim=-1)  # (B, D)
        p_norm = F.normalize(self.prototypes, dim=-1)  # (C, K, D)
        sim_all = torch.einsum("bd,ckd->bck", f_norm, p_norm)  # (B, C, K)
        return sim_all.max(dim=-1).values  # (B, C)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        linear_logits = self.linear_head(features)
        proto_logits = self.logit_scale.clamp(1.0, 50.0) * self._class_similarities(features)
        return linear_logits + self.proto_weight.clamp(0.1, 2.0) * proto_logits

    def prototype_alignment_loss(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        *,
        hard_negative_margin: float = 0.15,
    ) -> torch.Tensor:
        sim = self._class_similarities(features)  # (B, C)
        pos_sim = sim.gather(1, labels.unsqueeze(1)).squeeze(1)
        pull_loss = (1.0 - pos_sim).mean()
        if hard_negative_margin <= 0.0 or sim.shape[1] <= 1:
            return pull_loss
        # Hard-negative mining: push each sample away from its highest-scoring WRONG class prototype
        neg_mask = F.one_hot(labels, num_classes=sim.shape[1]).bool()
        hard_neg_sim = sim.masked_fill(neg_mask, -2.0).max(dim=-1).values
        margin_loss = F.relu(hard_neg_sim - pos_sim + hard_negative_margin).mean()
        return pull_loss + margin_loss


class SymbolicConceptReasoner(nn.Module):
    """Dataset-agnostic Neuro-Symbolic concept & rule reasoning head.

    Modes:
    - ``soft_logic``: Learns diverse visual concepts + sparse non-negative supporting (W+)
      and excluding (W-) logic rule matrices fused with neural logits via a learned gate.
    - ``taxonomy`` / ``cifar100_taxonomy``: Explicit fine-to-coarse hierarchical reasoning
      with hierarchy consistency loss (works for any supplied taxonomy map).
    - ``attributes``: Supervised binary/multi-label domain concepts routed through the
      differentiable soft-logic rule layer.
    - ``none``: Pure neural baseline for clean ablations.
    """

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        *,
        mode: str = "soft_logic",
        concept_dim: int = 32,
        taxonomy_map: tuple[int, ...] | None = None,
        taxonomy_rule_weight: float = 0.5,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.mode = mode
        self.concept_dim = concept_dim
        self.taxonomy_rule_weight = taxonomy_rule_weight

        self.concept_head: nn.Linear | None = None
        self.pos_rule_raw: nn.Parameter | None = None
        self.neg_rule_raw: nn.Parameter | None = None
        self.fusion_gate: nn.Linear | None = None

        if mode == "none":
            return

        self.concept_head = nn.Linear(embed_dim, concept_dim)

        if mode in {"soft_logic", "attributes"}:
            self.pos_rule_raw = nn.Parameter(torch.full((num_classes, concept_dim), -2.0))
            self.neg_rule_raw = nn.Parameter(torch.full((num_classes, concept_dim), -2.5))
            self.fusion_gate = nn.Linear(embed_dim, 1)
            nn.init.zeros_(self.fusion_gate.weight)
            nn.init.constant_(self.fusion_gate.bias, -1.0)
        elif mode in {"taxonomy", "cifar100_taxonomy"}:
            if mode == "cifar100_taxonomy" and taxonomy_map is None:
                from .taxonomy import CIFAR100_FINE_TO_COARSE

                taxonomy_map = tuple(CIFAR100_FINE_TO_COARSE)
            if taxonomy_map is None or len(taxonomy_map) != num_classes:
                raise ValueError(
                    "taxonomy_map of length num_classes is required for taxonomy reasoning"
                )
            self.register_buffer(
                "fine_to_coarse",
                torch.tensor(taxonomy_map, dtype=torch.long),
            )
        else:
            raise ValueError(f"Unsupported reasoning mode: {mode!r}")

    def _rule_matrices(self) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.pos_rule_raw is not None and self.neg_rule_raw is not None
        return F.softplus(self.pos_rule_raw), F.softplus(self.neg_rule_raw)

    def forward(
        self,
        features: torch.Tensor,
        neural_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if self.mode == "none" or self.concept_head is None:
            zero_concepts = features.new_zeros((features.shape[0], self.concept_dim))
            return neural_logits, zero_concepts, {"neural_logits": neural_logits}

        concept_logits = self.concept_head(features)

        if self.mode in {"taxonomy", "cifar100_taxonomy"}:
            concept_probs = torch.softmax(concept_logits, dim=-1)
            concept_log_probs = torch.log_softmax(concept_logits, dim=-1)
            rule_log_scores = concept_log_probs[:, self.fine_to_coarse]
            logits = neural_logits + self.taxonomy_rule_weight * rule_log_scores
            trace = {
                "neural_logits": neural_logits,
                "concept_probabilities": concept_probs,
                "rule_log_scores": rule_log_scores,
                "fine_to_coarse": self.fine_to_coarse,
            }
            return logits, concept_logits, trace

        concept_probs = torch.sigmoid(concept_logits)
        w_pos, w_neg = self._rule_matrices()
        scale = 1.0 / math.sqrt(self.concept_dim)
        pos_support = (concept_probs @ w_pos.t()) * scale
        neg_penalty = (concept_probs @ w_neg.t()) * scale
        rule_logits = pos_support - neg_penalty

        assert self.fusion_gate is not None
        alpha = torch.sigmoid(self.fusion_gate(features))
        logits = neural_logits + alpha * rule_logits

        trace = {
            "neural_logits": neural_logits,
            "concept_probabilities": concept_probs,
            "rule_logits": rule_logits,
            "pos_support": pos_support,
            "neg_penalty": neg_penalty,
            "fusion_gate": alpha,
        }
        return logits, concept_logits, trace

    def compute_auxiliary_losses(
        self,
        *,
        concept_logits: torch.Tensor,
        neural_logits: torch.Tensor,
        labels: torch.Tensor,
        concept_targets: torch.Tensor | None = None,
        rule_sparsity_weight: float = 0.001,
        concept_diversity_weight: float = 0.01,
        concept_loss_weight: float = 0.1,
        taxonomy_consistency_weight: float = 0.1,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        zero = neural_logits.new_zeros(())
        if self.mode == "none" or self.concept_head is None:
            return zero, {}

        losses: dict[str, torch.Tensor] = {}
        total = zero

        if self.mode in {"taxonomy", "cifar100_taxonomy"}:
            concept_probs = torch.softmax(concept_logits, dim=-1)
            neural_probs = torch.softmax(neural_logits, dim=-1)
            coarse_from_classes = torch.zeros_like(concept_probs).scatter_add(
                1,
                self.fine_to_coarse.unsqueeze(0).expand(labels.shape[0], -1),
                neural_probs,
            )
            consistency = F.mse_loss(concept_probs, coarse_from_classes)
            coarse_targets = (
                concept_targets.argmax(dim=-1).to(dtype=torch.long)
                if concept_targets is not None
                else self.fine_to_coarse[labels]
            )
            concept_ce = F.cross_entropy(concept_logits, coarse_targets)
            losses["rule"] = consistency
            losses["concept"] = concept_ce
            total = (
                total
                + taxonomy_consistency_weight * consistency
                + concept_loss_weight * concept_ce
            )
            return total, losses

        w_pos, w_neg = self._rule_matrices()
        sparsity = w_pos.mean() + w_neg.mean()
        losses["rule_sparsity"] = sparsity
        total = total + rule_sparsity_weight * sparsity

        w_c = F.normalize(self.concept_head.weight, dim=-1)
        gram = w_c @ w_c.t()
        eye = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
        diversity = (gram - eye).pow(2).mean()
        losses["concept_diversity"] = diversity
        total = total + concept_diversity_weight * diversity

        if concept_targets is not None:
            concept_bce = F.binary_cross_entropy_with_logits(
                concept_logits,
                concept_targets.to(dtype=concept_logits.dtype),
            )
            losses["concept"] = concept_bce
            total = total + concept_loss_weight * concept_bce

        return total, losses

    @torch.inference_mode()
    def explain_prediction(
        self,
        trace: dict[str, torch.Tensor],
        *,
        sample_idx: int = 0,
        class_idx: int | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Return top positive and negative concept contributions for a single sample."""
        if self.mode not in {"soft_logic", "attributes"}:
            return {
                "mode": self.mode,
                "note": "Rule decomposition is available in soft_logic/attributes mode.",
            }
        w_pos, w_neg = self._rule_matrices()
        c_probs = trace["concept_probabilities"][sample_idx]
        if class_idx is None:
            logits = (
                trace["neural_logits"][sample_idx]
                + trace["fusion_gate"][sample_idx] * trace["rule_logits"][sample_idx]
            )
            class_idx = int(logits.argmax().item())
        scale = 1.0 / math.sqrt(self.concept_dim)
        pos_contrib = (c_probs * w_pos[class_idx] * scale).detach().cpu()
        neg_contrib = (c_probs * w_neg[class_idx] * scale).detach().cpu()
        k = min(top_k, self.concept_dim)
        top_pos_vals, top_pos_idx = torch.topk(pos_contrib, k=k)
        top_neg_vals, top_neg_idx = torch.topk(neg_contrib, k=k)
        return {
            "class_idx": class_idx,
            "fusion_gate": float(trace["fusion_gate"][sample_idx].item()),
            "top_supporting_concepts": [
                {
                    "concept_id": int(i),
                    "contribution": float(v),
                    "activation": float(c_probs[i].item()),
                }
                for i, v in zip(top_pos_idx.tolist(), top_pos_vals.tolist())
            ],
            "top_excluding_concepts": [
                {
                    "concept_id": int(i),
                    "penalty": float(v),
                    "activation": float(c_probs[i].item()),
                }
                for i, v in zip(top_neg_idx.tolist(), top_neg_vals.tolist())
            ],
        }
