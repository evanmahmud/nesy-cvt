# NeSy-CVT Architecture

**NeSy-CVT (Neuro-Symbolic Convolutional Vision Transformer)** is a core 4-stage hierarchical computer vision architecture integrating dual-scale large-kernel convolutions, resolution-agnostic radial 2D-FFT spectral mixing, 2D-RoPE QK-Norm Transformer blocks with SwiGLU FFNs, a 3-scale bi-directional FPN neck with saliency attention pooling, and a dataset-agnostic neuro-symbolic concept reasoner.

![NeSy-CVT Architecture Overview](figures/architecture_overview.svg)

---

## 1. End-to-End Architecture

1. **Adaptive Overlapping Stem (`OverlappingStem`)**
   - **`standard` mode** (auto-selected for `image_size > 64`, e.g. 224×224): Two overlapping stride-2 3×3 convolutions with `BatchNorm2d` and `GELU` ($\frac{1}{4}$ spatial resolution: $224 \to 56$).
   - **`cifar` mode** (auto-selected for `image_size <= 64`, e.g. 32×32): Two overlapping stride-1 3×3 convolutions with `BatchNorm2d` and `GELU` preserving full spatial detail in Stage 1 ($32 \to 32$).

2. **4-Stage Hierarchical Pyramid (`NesyCVTStage`)**
   - **Anti-Aliased Dual-Path Downsampling (`DownsampleLayer`):** Stages 2–4 downsample via a stride-2 3×3 convolution (`BatchNorm2d`) summed with a parallel `AvgPool2d(2)` + 1×1 convolution shortcut to prevent spatial aliasing.
   - **Stages 1 & 2 (Local & Spectral):** Preceded by a resolution-agnostic **Radial 8-Band 2D `rFFT` `SpectralMixer`** (initialized to exact identity), followed by **`ConvNeXtBlock`**s with parallel `3×3 + 7×7` depthwise convolutions, `BatchNorm2d`, 4× inverted bottleneck MLP (`GELU`), **Centered Dual Channel + Spatial SE** (`1 + 0.5 * tanh(...)` for exact 1.0× initialization), `LayerScale`, and `DropPath`.
   - **Stages 3 & 4 (Global Semantic):** **`HybridAttentionBlock`**s combining 3×3 depthwise Conditional Positional Encoding (`CPE`), Pre-`LayerNorm`, **QK-Norm**, **2D Rotary Position Embeddings (2D-RoPE)**, PyTorch Flash/SDPA global self-attention, and a **SwiGLU** FFN. At 224×224, attention operates on **196 tokens** (Stage 3, $14\times 14$) and **49 tokens** (Stage 4, $7\times 7$).
   - Calling `model(x, return_feature_maps=True)` returns all 4 pyramid feature maps `[C1, C2, C3, C4]` for dense downstream tasks.

3. **3-Scale Bi-Directional FPN Neck, Saliency Pooling & Deep Supervision**
   - **Bi-Directional Stage-3 Fusion:** Fuses lateral `C3` with top-down upsampled `1×1(C4)` and bottom-up strided `3×3(C2)` before pooling.
   - **Saliency Attention Pooling (`SaliencyAttentionPool2d`):** Blends learned spatial attention pooling ($0.5\times$), global average pooling ($0.25\times$), and global max pooling ($0.25\times$) on both fused Stage 3 and Stage 4, concatenating `[p3 || p4]` through `LayerNorm` and exposing a spatial `saliency_map` (`1 × H3 × W3`).
   - **Training-Only Deep Supervision (`aux_head`):** A lightweight Stage-3 `GAP → Linear` head contributes `0.25 × CE_aux` during training and is bypassed completely at inference (zero test-time FLOPs or latency).

4. **Hybrid Cosine Prototype Classifier (`CosinePrototypeClassifier`)**
   - Combines an unconstrained linear head with $K=2$ normalized sub-center prototypes per class:
     $$z_{\text{neural}} = W f + b + w_p \cdot s \cdot \max_{k} \langle \hat{f}, \hat{p}_{c,k} \rangle$$
     with bounded temperature $s \in [1, 50]$, clamped weight $w_p \in [0.1, 2.0]$, and prototype alignment + hard-negative margin loss ($m = 0.15$).

5. **Dataset-Agnostic Neuro-Symbolic Reasoner (`SymbolicConceptReasoner`)**
   - **`soft_logic` (default):** Projects features into $K$ orthogonal visual concepts $c = \sigma(W_c f + b_c)$ and applies sparse non-negative supporting ($W_+$) and excluding ($W_-$) logic rule matrices blended via a learned per-sample confidence gate $\alpha(f)$:
     $$z_{\text{final}} = z_{\text{neural}} + \alpha(f) \cdot \frac{1}{\sqrt{K}}(W_+ - W_-)c$$
     Call `model.reasoner.explain_prediction(out.reasoning_trace)` to inspect the top supporting and excluding concepts for any prediction.
   - **`taxonomy` / `cifar100_taxonomy`:** Supports *any* user-supplied fine-to-coarse `taxonomy_map` with hierarchy consistency MSE loss (`z_final = z_neural + λ log P(superclass(c))`).
   - **`attributes`:** Supervises explicit binary/multi-label domain concepts via BCE loss and routes them through the differentiable soft-logic layer.
   - **`none`:** Disables the symbolic branch for clean ablation benchmarking.
   - **`reset_classifier()`:** Cleanly swaps only the classifier, auxiliary head, and symbolic reasoner for transfer learning to any downstream dataset.

---

## 2. Model Size Presets

| Variant | Stage Dims (`C1..C4`) | Depths | Heads (`S1..S4`) | DropPath | Default Concepts | Params (100 cls, 224²) |
|---|---|---|---:|---:|---:|---:|
| `nesy_cvt_nano` | `(48, 96, 192, 384)` | `(2, 2, 4, 2)` | `(0, 0, 6, 12)` | 0.05 | 24 | 7.26M |
| `nesy_cvt_tiny` | `(64, 128, 256, 512)` | `(2, 2, 6, 2)` | `(0, 0, 8, 16)` | 0.10 | 32 | 14.31M |
| `nesy_cvt_small` | `(80, 160, 320, 640)` | `(2, 2, 8, 2)` | `(0, 0, 10, 20)` | 0.15 | 48 | 24.69M |
| `nesy_cvt_base` | `(96, 192, 384, 768)` | `(3, 3, 9, 3)` | `(0, 0, 12, 24)` | 0.20 | 64 | 45.13M |
| `nesy_cvt_large` | `(128, 256, 512, 1024)` | `(3, 3, 12, 3)` | `(0, 0, 16, 32)` | 0.30 | 64 | 89.27M |
| `nesy_cvt_xl` | `(160, 320, 640, 1280)` | `(3, 3, 15, 3)` | `(0, 0, 20, 40)` | 0.35 | 64 | 154.03M |

---

## 3. Single-Factor Ablations (`get_ablation_config`)

Use `get_ablation_config(cfg, name)` to empirically verify each component's contribution under identical training recipes:
- `no_spectral` — disables `SpectralMixer`
- `no_transformer` — replaces Stages 3–4 attention with pure `ConvNeXtBlock`
- `no_rope` — removes 2D Rotary Position Embeddings
- `no_se` — removes centered dual channel + spatial Squeeze-Excite attention
- `no_multiscale_head` — pools Stage 4 only (disables Bi-FPN neck)
- `no_symbolic` — sets `reasoning_mode="none"`
- `linear_classifier` — replaces `CosinePrototypeClassifier` with `nn.Linear`
