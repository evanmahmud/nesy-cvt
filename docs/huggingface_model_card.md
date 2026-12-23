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

<div align="center">

<img src="hero_banner.svg" alt="NeSy-CVT: Neuro-Symbolic Convolutional Vision Transformer" width="100%"/>

<br/>

[![PyTorch 2.7+](https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Task: image classification](https://img.shields.io/badge/Task-Image%20Classification-336699)](https://huggingface.co/models?pipeline_tag=image-classification)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

[**GitHub Repository**](https://github.com/evanmahmud/nesy-cvt) &nbsp;·&nbsp;
[**Architecture**](#architecture) &nbsp;·&nbsp;
[**Model Family**](#model-family-presets) &nbsp;·&nbsp;
[**How to Use**](#how-to-use) &nbsp;·&nbsp;
[**Benchmarks**](#3-seed-pre-benchmark-verification-5-epochs--matched-recipe)

</div>

---

## Model Overview

**NeSy-CVT (Neuro-Symbolic Convolutional Vision Transformer)** is a 4-stage hierarchical core computer vision architecture that unifies dual-scale large-kernel convolutions, resolution-agnostic radial 2D-FFT spectral mixing, 2D-RoPE QK-Norm Transformer blocks with SwiGLU FFNs, a 3-scale bi-directional FPN neck with saliency attention pooling, and a dataset-agnostic neuro-symbolic concept reasoner.

| | | | |
|---|---|---|---|
| **4-Stage Pyramid**<br>Adaptive `OverlappingStem` + Anti-Aliased Dual-Path Downsampling (`32×32` to `224×224+`). | **Radial 2D-FFT Mixing**<br>Resolution-agnostic 8-band spectral mixer + parallel `3×3 + 7×7` `ConvNeXtBlock` + Centered Dual SE. | **2D-RoPE QK-Norm**<br>Stages 3–4 global Flash/SDPA self-attention (`196` & `49` tokens @ `224²`) + **SwiGLU** FFN. | **Symbolic Reasoning**<br>Hybrid sub-center cosine prototypes + swappable `soft_logic`, `taxonomy`, and `attributes` modes. |

> **Checkpoint & Release Status:** The architecture diagram and specifications below reflect the current 4-stage hierarchical **NeSy-CVT** architecture maintained on [GitHub (`evanmahmud/nesy-cvt`)](https://github.com/evanmahmud/nesy-cvt). Full multi-seed Q1 benchmark checkpoints (ImageNet-100, CIFAR-100, CUB-200-2011, PathMNIST, DermaMNIST) are currently in training. The existing `pytorch_model.bin` files in `nano/`..`xl/` on this Hub repository are legacy CIFAR-100 checkpoints from the initial release and will be replaced once the full multi-seed runs finish.

---

## Architecture

<div align="center">
  <img src="architecture_overview.svg" alt="NeSy-CVT Architecture Overview" width="100%"/>
  <br/>
  <sub>
    <b>NeSy-CVT End-to-End Architecture.</b>
    <a href="architecture_overview.png">Download High-Resolution PNG (2400×1530)</a>
  </sub>
</div>

<br/>

| Stage / Component | Core Modules | Key Design Detail |
|---|---|---|
| **0 · Adaptive Stem** | `OverlappingStem` | Auto-selects `standard` (2× stride-2 `3×3` Conv+BN+GELU, `H/4`) for `>64px` or `cifar` (2× stride-1 `3×3` Conv+BN+GELU) for `≤64px`. |
| **1–2 · Local & Spectral** | `SpectralMixer` + `ConvNeXtBlock` | Resolution-agnostic 8-band radial 2D `rFFT` (zero-init identity) + parallel `3×3 + 7×7` DWConv + Centered Dual Channel/Spatial SE (`1 + 0.5·tanh`). |
| **Downsampling** | `DownsampleLayer` | Anti-aliased dual-path: stride-2 `3×3` Conv + `BatchNorm2d` summed with `AvgPool2d(2)` + `1×1` Conv shortcut. |
| **3–4 · Global Semantic** | `HybridAttentionBlock` | `3×3` depthwise CPE + Pre-LayerNorm + **QK-Norm** + **2D-RoPE** Flash/SDPA attention (`196` & `49` tokens @ `224²`) + **SwiGLU** FFN. |
| **5 · Bi-FPN & Saliency** | `Bi-FPN Neck` + `SaliencyAttentionPool2d` | 3-scale fusion (`C2` bottom-up + `C3` + `C4` top-down) → `0.5·Attn + 0.25·Avg + 0.25·Max` pooling + spatial `saliency_map` + train-only Stage-3 deep supervision (`+0.25·CE_aux`, zero inference cost). |
| **6 · Neural + Symbolic** | `CosinePrototypeClassifier` + `SymbolicConceptReasoner` | Linear + `K=2` sub-center cosine prototypes (hard-negative margin `m=0.15`) fused with sparse non-negative `W+ / W−` concept rules & learned confidence gate `α(f)`. |

---

## Model Family Presets

| Variant | Stage Dims (`C1..C4`) | Depths | Heads (`S3, S4`) | DropPath | Concepts | Params (`100 cls, 224²`) |
|---|---|---|---:|---:|---:|---:|
| **`nesy_cvt_nano`** | `(48, 96, 192, 384)` | `(2, 2, 4, 2)` | `6, 12` | `0.05` | `24` | **7.26M** |
| **`nesy_cvt_tiny`** | `(64, 128, 256, 512)` | `(2, 2, 6, 2)` | `8, 16` | `0.10` | `32` | **14.31M** |
| **`nesy_cvt_small`** | `(80, 160, 320, 640)` | `(2, 2, 8, 2)` | `10, 20` | `0.15` | `48` | **24.69M** |
| **`nesy_cvt_base`** | `(96, 192, 384, 768)` | `(3, 3, 9, 3)` | `12, 24` | `0.20` | `64` | **45.13M** |
| **`nesy_cvt_large`** | `(128, 256, 512, 1024)` | `(3, 3, 12, 3)` | `16, 32` | `0.30` | `64` | **89.27M** |
| **`nesy_cvt_xl`** | `(160, 320, 640, 1280)` | `(3, 3, 15, 3)` | `20, 40` | `0.35` | `64` | **154.03M** |

---

## How to Use

### Installation

Install a compatible PyTorch build and `huggingface_hub`, then install `nesy-cvt` from [GitHub](https://github.com/evanmahmud/nesy-cvt):

```bash
pip install "git+https://github.com/evanmahmud/nesy-cvt.git" "huggingface_hub>=0.30"
```

### 1. Load Pretrained Checkpoints & Run Inference (Hugging Face Hub)

Use `load_pretrained` to download a checkpoint from this Hub repository and place it in evaluation mode:

```python
import torch
from nesy_cvt import load_pretrained

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_pretrained("tiny", device=device)  # nano, tiny, small, base, large, or xl

# Replace random input with RGB images resized to 32x32 and scaled to [0, 1].
pixel_values = torch.rand(2, 3, 32, 32, device=device)
with torch.inference_mode():
    output = model(pixel_values)

predicted_class_ids = output.logits.argmax(dim=-1)
predicted_superclass_ids = output.reasoning_trace["concept_probabilities"].argmax(dim=-1)
print("class IDs:", predicted_class_ids.tolist())
print("superclass IDs:", predicted_superclass_ids.tolist())
```

Or use the explicit class API to control the repository ID, revision, token, or subfolder (omitting `subfolder` loads the `xl` checkpoint at the repository root):

```python
from nesy_cvt import NesyCVTForImageClassification

model = NesyCVTForImageClassification.from_pretrained(
    "evanmahmud/nesy-cvt",
    subfolder="tiny",
).to(device).eval()
```

**Outputs & preprocessing notes:**
- `output.logits`: fine-class prediction logits.
- `output.concept_logits`: raw concept / superclass logits.
- `output.reasoning_trace`: inspectable dictionary containing `neural_logits`, `concept_probabilities`, rule scores, and (in taxonomy mode) `fine_to_coarse`.
- Currently hosted `nano/`..`xl/` weights are legacy CIFAR-100 checkpoints expecting float RGB tensors of shape `[N, 3, 32, 32]` in `[0, 1]` (`ToTensor` without ImageNet normalization).

### 2. Quick Start — Current 4-Stage Architecture (Training & Explainability)

Size constructors (`nesy_cvt_nano` … `nesy_cvt_xl`) initialize the redesigned 4-stage architecture with random weights for training on any resolution or domain:

```python
import torch
from nesy_cvt import nesy_cvt_tiny

device = "cuda" if torch.cuda.is_available() else "cpu"
model = nesy_cvt_tiny(
    num_classes=100,
    image_size=224,
    reasoning_mode="soft_logic",  # "soft_logic", "taxonomy", "attributes", or "none"
).to(device).eval()

pixel_values = torch.randn(2, 3, 224, 224, device=device)
with torch.inference_mode():
    output = model(pixel_values, return_feature_maps=True)

print("Logits:", output.logits.shape)                 # (2, 100)
print("Pyramid scales:", [f.shape for f in output.feature_maps])
print("Saliency map:", output.saliency_map.shape)     # (2, 1, 14, 14)
print("Explanation:", model.reasoner.explain_prediction(output.reasoning_trace, sample_idx=0))
```

### 3. Transfer Learning & Switching Symbolic Modes

Adapt a trained backbone to any new dataset or reasoning mode without custom forward hooks:

```python
model.reset_classifier(num_classes=7, reasoning_mode="soft_logic", concept_dim=32)
```

---

## 3-Seed Pre-Benchmark Verification (5 Epochs · Matched Recipe)

All 6 models were trained from scratch under an identical recipe across **3 seeds (`42, 43, 44`)** for **5 epochs** on a single NVIDIA GeForce RTX 5070 (11.6 GB VRAM). Metrics report `mean ± std` validation Top-1 accuracy (%):

| Model | Params (`224²`) | ImageNet-100 (`224²`) | CIFAR-100 (`32²`) | CUB-200-2011 (`224²`) | PathMNIST (`224²`) | DermaMNIST (`224²`) |
|---|---:|---:|---:|---:|---:|---:|
| **NeSy-CVT-Small** | `24.69M` | **70.13 ± 0.74** | **52.98 ± 0.65** | `11.84 ± 0.89` | **99.48 ± 0.05** | `75.60 ± 0.49` |
| **NeSy-CVT-Tiny** | `14.31M` | `68.43 ± 1.42` | `48.44 ± 0.23` | **12.20 ± 1.25** | `99.47 ± 0.09` | **75.94 ± 1.37** |
| DenseNet-121 | `7.06M` | `65.88 ± 0.65` | `47.93 ± 0.85` | `7.20 ± 0.53` | `99.37 ± 0.10` | `75.77 ± 0.50` |
| ResNet-50 | `23.71M` | `54.55 ± 1.76` | `38.48 ± 2.52` | `2.14 ± 0.51` | `99.35 ± 0.04` | `72.95 ± 1.40` |
| ConvNeXt-Tiny | `27.90M` | `45.00 ± 1.10` | `24.60 ± 1.25` | `1.57 ± 0.17` | `96.25 ± 0.60` | `69.16 ± 1.49` |
| Swin-Tiny | `27.60M` | `1.64 ± 1.10` | `20.25 ± 1.86` | `0.80 ± 0.06` | `25.45 ± 10.13` | `66.90 ± 0.00` |

> **Note:** These are 5-epoch early-convergence verification results, not final full-schedule convergence benchmarks. Full-epoch multi-seed training, scaling-law runs (`Nano` → `XL`), and single-factor ablations are in progress.

---

## Repository Files & Links

- **Source code:** [github.com/evanmahmud/nesy-cvt](https://github.com/evanmahmud/nesy-cvt)
- **Archived legacy benchmark bundle:** [benchmark-archive-2026-12-02](https://github.com/evanmahmud/Nesy-cvt/releases/tag/benchmark-archive-2026-12-02)
- `README.md`: Model card (this document).
- `hero_banner.svg`: Vector hero banner.
- `architecture_overview.svg` & `architecture_overview.png`: Vector & high-resolution (2400×1530) 4-stage architecture diagrams.
- `nano/`, `tiny/`, `small/`, `base/`, `large/`, `xl/`: Checkpoints (currently legacy CIFAR-100 release; full multi-seed checkpoints pending).
- `LICENSE`: Apache License 2.0.
