# NeSy-CVT Architecture

**NeSy-CVT (Neuro-Symbolic Convolutional Vision Transformer)** is a hierarchical hybrid computer vision architecture combining large-kernel convolutional stages, resolution-agnostic radial frequency-band spectral mixing, 2D-RoPE global self-attention, and a dataset-agnostic neuro-symbolic concept reasoner.

> **Research Integrity Note:** This document specifies the redesigned first-release NeSy-CVT architecture. No accuracy or SOTA claims are made until controlled, matched-recipe benchmarks and single-factor ablations are completed on GPU.

---

## 1. End-to-End Architecture

1. **Adaptive Overlapping Stem (`OverlappingStem`)**
   - **`standard` mode** (auto-selected for `image_size > 64`, e.g. 224×224): Two overlapping stride-2 3×3 convolutions with channel-first `LayerNorm2d` and `GELU` ($\frac{1}{4}$ spatial resolution: $224 \to 56$).
   - **`cifar` mode** (auto-selected for `image_size <= 64`, e.g. 32×32): Stride-1 3×3 convolution preserving fine spatial detail in Stage 1 ($32 \to 32$).

2. **4-Stage Hierarchical Pyramid (`NesyCVTStage`)**
   - **Stages 1 & 2 (Local & Spectral):** Large-kernel (`7×7`) depthwise `ConvNeXtBlock`s with Squeeze-Excite (`SE`), `LayerNorm2d`, `LayerScale`, and `DropPath`, preceded by a `Radial` `SpectralMixer` ($O(HW)$ complexity, zero quadratic attention).
   - **Stages 3 & 4 (Global Semantic):** `HybridAttentionBlock`s combining 3×3 depthwise Conditional Positional Encoding (`CPE`), **2D Rotary Position Embeddings (2D-RoPE)**, and PyTorch Flash/SDPA global self-attention. At 224×224, attention operates on just **196 tokens** (Stage 3, $14\times 14$) and **49 tokens** (Stage 4, $7\times 7$).
   - Calling `model(x, return_feature_maps=True)` returns all 4 pyramid feature maps `[C1, C2, C3, C4]` for downstream dense tasks (detection/segmentation).

3. **Frequency-Selective Radial Spectral Mixer (`SpectralMixer`)**
   - Applies a 2D `rfft2` and partitions the frequency plane into $B = 8$ concentric radial frequency bands using smooth, resolution-agnostic Gaussian radial basis weights.
   - Each channel learns independent low-, mid-, and high-frequency complex gains $(G_{\text{re}}, G_{\text{im}})$ initialized to zero so the layer begins as an exact identity operation.

4. **Multi-Scale Feature Fusion & Cosine Prototype Classifier**
   - Concatenates global-average-pooled features from Stage 3 (mid-fine texture) and Stage 4 (global semantics), applies `LayerNorm`, and computes normalized cosine similarity logits via `CosinePrototypeClassifier` (with bounded temperature scaling and prototype alignment loss).

5. **Dataset-Agnostic Neuro-Symbolic Reasoner (`SymbolicConceptReasoner`)**
   - **`soft_logic` (default):** Projects features into $K$ diverse visual concepts $c = \sigma(W_c f + b_c)$ (regularized for orthogonality) and applies sparse non-negative supporting ($W_+$) and excluding ($W_-$) logic rule matrices, blended with neural logits via a learned per-sample confidence gate $\alpha(f)$:
     $$\text{logits} = \text{neural\_logits} + \alpha(f) \cdot \frac{1}{\sqrt{K}}(W_+ - W_-)c$$
     Call `model.reasoner.explain_prediction(out.reasoning_trace)` to inspect the top supporting and excluding concepts for any prediction.
   - **`taxonomy` / `cifar100_taxonomy`:** Supports *any* user-supplied fine-to-coarse `taxonomy_map` (e.g., virus species → virus families, or CIFAR-100's 100→20 hierarchy) with hierarchy consistency loss.
   - **`attributes`:** Supervises explicit binary/multi-label domain concepts via BCE loss and routes them through the differentiable soft-logic layer.
   - **`none`:** Disables the symbolic branch for clean ablation benchmarking.
   - **`reset_classifier()`:** Cleanly swaps only the neural classifier and symbolic head for transfer learning to any downstream dataset—no forward hooks or logit adapters needed.

---

## 2. Model Size Presets

| Variant | Stage Dims (`C1..C4`) | Depths | Heads (`S1..S4`) | DropPath | Default Concepts |
|---|---|---|---:|---:|---:|
| `nesy_cvt_nano` | `(48, 96, 192, 384)` | `(2, 2, 4, 2)` | `(0, 0, 6, 12)` | 0.05 | 24 |
| `nesy_cvt_tiny` | `(64, 128, 256, 512)` | `(2, 2, 6, 2)` | `(0, 0, 8, 16)` | 0.10 | 32 |
| `nesy_cvt_small` | `(80, 160, 320, 640)` | `(2, 2, 8, 2)` | `(0, 0, 10, 20)` | 0.15 | 48 |
| `nesy_cvt_base` | `(96, 192, 384, 768)` | `(3, 3, 9, 3)` | `(0, 0, 12, 24)` | 0.20 | 64 |
| `nesy_cvt_large` | `(128, 256, 512, 1024)` | `(3, 3, 12, 3)` | `(0, 0, 16, 32)` | 0.30 | 64 |
| `nesy_cvt_xl` | `(160, 320, 640, 1280)` | `(3, 3, 15, 3)` | `(0, 0, 20, 40)` | 0.35 | 64 |

---

## 3. Single-Factor Ablations (`get_ablation_config`)

Use `get_ablation_config(cfg, name)` to empirically verify each component's contribution under identical training recipes:
- `no_spectral` — disables `SpectralMixer`
- `no_transformer` — replaces Stages 3–4 attention with pure `ConvNeXtBlock`
- `no_rope` — removes 2D Rotary Position Embeddings
- `no_se` — removes Squeeze-Excite channel attention
- `no_multiscale_head` — pools Stage 4 only
- `no_symbolic` — sets `reasoning_mode="none"`
- `linear_classifier` — replaces `CosinePrototypeClassifier` with `nn.Linear`
