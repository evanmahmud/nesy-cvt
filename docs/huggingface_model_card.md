---
library_name: pytorch
pipeline_tag: image-classification
license: apache-2.0
datasets:
  - cifar100
metrics:
  - accuracy
  - f1
tags:
  - computer-vision
  - image-classification
  - neuro-symbolic-ai
  - hierarchical-classification
  - convolutional-neural-network
  - vision-transformer
  - spectral-mixing
  - 2d-rope
---

# NeSy-CVT (Neuro-Symbolic Convolutional Vision Transformer)

**NeSy-CVT** is a 4-stage hierarchical core computer vision architecture that integrates dual-scale large-kernel convolutions, resolution-agnostic radial 2D-FFT spectral mixing, 2D-RoPE QK-Norm Transformer blocks with SwiGLU FFNs, a 3-scale bi-directional FPN neck with saliency attention pooling, and a dataset-agnostic neuro-symbolic concept reasoner.

> **Checkpoint & Release Status:** The architecture diagram and specifications below reflect the current 4-stage hierarchical **NeSy-CVT** architecture maintained in the [NeSy-CVT GitHub repository](https://github.com/evanmahmud/Nesy-cvt). Full multi-seed Q1 benchmark checkpoints (ImageNet-100, CIFAR-100, CUB-200-2011, PathMNIST, DermaMNIST) are currently in training. The existing `pytorch_model.bin` files in `nano/`..`xl/` on this Hub repository are legacy CIFAR-100 checkpoints from the initial release and will be replaced once the full multi-seed benchmark checkpoints finish training.

## Architecture

![NeSy-CVT Architecture Overview](architecture_overview.svg)

### End-to-End Forward Path

1. **Adaptive Overlapping Stem (`OverlappingStem`)**: Automatically selects `standard` mode (2× stride-2 `3×3` Conv + `BatchNorm2d` + `GELU`, 1/4 spatial resolution) for `image_size > 64` or `cifar` mode (2× stride-1 `3×3` Conv + `BatchNorm2d` + `GELU`) for `image_size <= 64`.
2. **Stages 1 & 2 — Local & Spectral (`ConvNeXtBlock` + `SpectralMixer`)**: Each stage opens with a resolution-agnostic **Radial 8-Band 2D `rFFT` Spectral Mixer** (initialized to exact identity), followed by dual-scale `3×3 + 7×7` depthwise `ConvNeXtBlock`s with `BatchNorm2d`, Centered Dual Channel + Spatial SE (`1 + 0.5·tanh(·)`), `LayerScale`, and `DropPath`. Downsampling uses an anti-aliased dual-path layer (`3×3` stride-2 Conv + `AvgPool2d` `1×1` shortcut).
3. **Stages 3 & 4 — Global Semantic (`HybridAttentionBlock`)**: `3×3` depthwise Conditional Positional Encoding (`CPE`), Pre-`LayerNorm`, **QK-Norm**, **2D Rotary Position Embeddings (2D-RoPE)**, PyTorch Flash/SDPA global self-attention (196 tokens in Stage 3 and 49 tokens in Stage 4 at 224×224), and a **SwiGLU** FFN.
4. **3-Scale Bi-Directional FPN Neck & Saliency Pooling**: Fuses bottom-up `C2`, lateral `C3`, and top-down upsampled `C4`, then applies `SaliencyAttentionPool2d` (`0.5·AttnPool + 0.25·AvgPool + 0.25·MaxPool`) to both fused `S3` and `S4` to produce `f = LayerNorm([p3 || p4])` and a spatial `saliency_map`. A training-only Stage-3 deep supervision head (`+ 0.25 · CE_aux`) accelerates convergence with zero inference overhead.
5. **Hybrid Cosine Prototype Classifier (`CosinePrototypeClassifier`)**: Combines an unconstrained linear head with `K = 2` normalized sub-center prototypes per class, bounded temperature scaling, and hard-negative margin alignment (`m = 0.15`).
6. **Dataset-Agnostic Neuro-Symbolic Reasoner (`SymbolicConceptReasoner`)**: Projects `f` into `K` orthogonal visual concepts and fuses symbolic rule scores with neural logits in three native modes:
   - `soft_logic` (default): Sparse non-negative supporting (`W+`) and excluding (`W-`) rule matrices blended by a learned per-sample confidence gate `α(f)`, inspectable via `model.reasoner.explain_prediction(out.reasoning_trace)`.
   - `taxonomy` / `cifar100_taxonomy`: Supports any fine-to-coarse label hierarchy with consistency MSE loss.
   - `attributes`: Supervises explicit domain concepts (e.g., CUB-200 binary attributes) via BCE + soft-logic rules.

## Model Family Presets (Current Architecture)

| Variant | Stage Dims (`C1..C4`) | Depths | Attention Heads (`S3, S4`) | DropPath | Default Concepts | Params (100 cls, 224²) |
|---|---|---|---:|---:|---:|---:|
| `nesy_cvt_nano` | `(48, 96, 192, 384)` | `(2, 2, 4, 2)` | `6, 12` | 0.05 | 24 | 7.26M |
| `nesy_cvt_tiny` | `(64, 128, 256, 512)` | `(2, 2, 6, 2)` | `8, 16` | 0.10 | 32 | 14.31M |
| `nesy_cvt_small` | `(80, 160, 320, 640)` | `(2, 2, 8, 2)` | `10, 20` | 0.15 | 48 | 24.69M |
| `nesy_cvt_base` | `(96, 192, 384, 768)` | `(3, 3, 9, 3)` | `12, 24` | 0.20 | 64 | 45.13M |
| `nesy_cvt_large` | `(128, 256, 512, 1024)` | `(3, 3, 12, 3)` | `16, 32` | 0.30 | 64 | 89.27M |
| `nesy_cvt_xl` | `(160, 320, 640, 1280)` | `(3, 3, 15, 3)` | `20, 40` | 0.35 | 64 | 154.03M |

## Quick Start (Current Architecture from GitHub)

Install PyTorch and `nesy-cvt` directly from [GitHub](https://github.com/evanmahmud/Nesy-cvt):

```bash
pip install "git+https://github.com/evanmahmud/Nesy-cvt.git" "huggingface_hub>=0.30"
```

```python
import torch
from nesy_cvt import nesy_cvt_tiny

device = "cuda" if torch.cuda.is_available() else "cpu"
model = nesy_cvt_tiny(num_classes=100, image_size=224, reasoning_mode="soft_logic").to(device).eval()

pixel_values = torch.randn(2, 3, 224, 224, device=device)
with torch.inference_mode():
    output = model(pixel_values, return_feature_maps=True)

print("Logits:", output.logits.shape)                 # (2, 100)
print("Saliency map:", output.saliency_map.shape)     # (2, 1, 14, 14)
print("Explanation:", model.reasoner.explain_prediction(output.reasoning_trace, sample_idx=0))
```

## 3-Seed Pre-Benchmark Verification (5 Epochs, Matched Recipe)

Before launching full-length multi-seed Q1 training runs, all 6 models (`nesy_cvt_tiny`, `nesy_cvt_small`, `densenet121`, `resnet50`, `convnext_tiny`, `swin_t`) were verified across **3 seeds (42, 43, 44)** for **5 epochs** under an identical scratch-training recipe on a single NVIDIA GeForce RTX 5070 (11.6 GB VRAM). Values are `mean ± std` validation Top-1 accuracy (%):

| Model | ImageNet-100 (224²) | CIFAR-100 (32²) | CUB-200-2011 (224²) | PathMNIST (224²) | DermaMNIST (224²) |
|---|---:|---:|---:|---:|---:|
| **NeSy-CVT-Small** | **70.13 ± 0.74** | **52.98 ± 0.65** | 11.84 ± 0.89 | **99.48 ± 0.05** | 75.60 ± 0.49 |
| **NeSy-CVT-Tiny** | 68.43 ± 1.42 | 48.44 ± 0.23 | **12.20 ± 1.25** | 99.47 ± 0.09 | **75.94 ± 1.37** |
| DenseNet-121 | 65.88 ± 0.65 | 47.93 ± 0.85 | 7.20 ± 0.53 | 99.37 ± 0.10 | 75.77 ± 0.50 |
| ResNet-50 | 54.55 ± 1.76 | 38.48 ± 2.52 | 2.14 ± 0.51 | 99.35 ± 0.04 | 72.95 ± 1.40 |
| ConvNeXt-Tiny | 45.00 ± 1.10 | 24.60 ± 1.25 | 1.57 ± 0.17 | 96.25 ± 0.60 | 69.16 ± 1.49 |
| Swin-Tiny | 1.64 ± 1.10 | 20.25 ± 1.86 | 0.80 ± 0.06 | 25.45 ± 10.13 | 66.90 ± 0.00 |

> **Note:** These are 5-epoch early-convergence verification results, not final full-schedule convergence benchmarks. Full-epoch multi-seed training, scaling-law curves (`Nano` → `XL`), and single-factor ablations are in progress.

## Source Code & Archived Releases

- **Source repository:** [NeSy-CVT GitHub repository](https://github.com/evanmahmud/Nesy-cvt)
- **Archived legacy benchmark bundle:** [benchmark-archive-2026-12-02](https://github.com/evanmahmud/Nesy-cvt/releases/tag/benchmark-archive-2026-12-02)
- **License:** Apache License 2.0

## Files

- `README.md`: Model card (this document).
- `architecture_overview.svg`: Vector diagram of the 4-stage hierarchical NeSy-CVT architecture.
- `architecture_overview.png`: High-resolution (2400×1530) raster copy of the architecture diagram.
- `nano/`, `tiny/`, `small/`, `base/`, `large/`, `xl/`: Checkpoints (currently legacy CIFAR-100 release; full multi-seed checkpoints pending).
- `LICENSE`: Apache License 2.0.
