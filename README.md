<div align="center">

<img src="docs/figures/hero_banner.svg" alt="NeSy-CVT: Neuro-Symbolic Convolutional Vision Transformer" width="100%"/>

<br/>

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.7+](https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA optional](https://img.shields.io/badge/CUDA-optional-76B900?logo=nvidia&logoColor=white)](https://pytorch.org/get-started/locally/)
[![Task: image classification](https://img.shields.io/badge/Task-Image%20Classification-336699)](https://huggingface.co/models?pipeline_tag=image-classification)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Hugging Face model](https://img.shields.io/badge/Hugging%20Face-Model-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/evanmahmud/nesy-cvt)

<br/>

[**Architecture**](#architecture) &nbsp;·&nbsp;
[**Model Family**](#model-family) &nbsp;·&nbsp;
[**Installation**](#installation) &nbsp;·&nbsp;
[**How to Use**](#how-to-use) &nbsp;·&nbsp;
[**Benchmarks**](#benchmarks) &nbsp;·&nbsp;
[**Docs & Citation**](#documentation--resources)

</div>

---

## Why NeSy-CVT?

**NeSy-CVT (Neuro-Symbolic Convolutional Vision Transformer)** is a core 4-stage hierarchical computer vision architecture engineered from first principles across convolutional, spectral, Transformer, and neuro-symbolic layers. Rather than bolting a post-hoc explanation head onto a black-box backbone, NeSy-CVT fuses local multi-scale geometry, radial frequency-domain mixing, 2D-RoPE global attention, and differentiable concept-rule reasoning inside one unified end-to-end network.

| | | | |
|---|---|---|---|
| **4-Stage Core Backbone**<br>Adaptive `OverlappingStem` + Anti-Aliased Dual-Path Downsampling scaling cleanly from `32×32` to `224×224+`. | **Spectral + Spatial Mixing**<br>Resolution-agnostic Radial 8-Band 2D `rFFT` Mixer paired with parallel `3×3 + 7×7` `ConvNeXtBlock`s and Centered Dual SE. | **Modern Global Attention**<br>Stages 3–4 pair `3×3` DW-CPE, **QK-Norm**, **2D-RoPE**, Flash/SDPA self-attention, and **SwiGLU** FFNs. | **Explainable Symbolic Head**<br>Hybrid sub-center cosine prototypes + dataset-agnostic `SymbolicConceptReasoner` (`soft_logic`, `taxonomy`, `attributes`). |

---

## Architecture

<div align="center">
  <img src="docs/figures/architecture_overview.svg" alt="NeSy-CVT 4-Stage Architecture Overview" width="100%"/>
  <br/>
  <sub>
    <b>NeSy-CVT End-to-End Architecture.</b>
    <a href="docs/figures/architecture_overview.png">Download High-Resolution PNG (2400×1530)</a> &nbsp;·&nbsp;
    <a href="docs/architecture.md">Read Full Architecture Specification</a>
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

## Model Family

All six scales share the same hierarchical blueprint and expose `return_feature_maps=True` for dense downstream tasks alongside `reset_classifier()` for zero-hook transfer learning.

| Variant | Stage Dims (`C1..C4`) | Depths | Heads (`S3, S4`) | DropPath | Concepts | Params (`100 cls, 224²`) |
|---|---|---|---:|---:|---:|---:|
| **`nesy_cvt_nano`** | `(48, 96, 192, 384)` | `(2, 2, 4, 2)` | `6, 12` | `0.05` | `24` | **7.26M** |
| **`nesy_cvt_tiny`** | `(64, 128, 256, 512)` | `(2, 2, 6, 2)` | `8, 16` | `0.10` | `32` | **14.31M** |
| **`nesy_cvt_small`** | `(80, 160, 320, 640)` | `(2, 2, 8, 2)` | `10, 20` | `0.15` | `48` | **24.69M** |
| **`nesy_cvt_base`** | `(96, 192, 384, 768)` | `(3, 3, 9, 3)` | `12, 24` | `0.20` | `64` | **45.13M** |
| **`nesy_cvt_large`** | `(128, 256, 512, 1024)` | `(3, 3, 12, 3)` | `16, 32` | `0.30` | `64` | **89.27M** |
| **`nesy_cvt_xl`** | `(160, 320, 640, 1280)` | `(3, 3, 15, 3)` | `20, 40` | `0.35` | `64` | **154.03M** |

<details>
<summary><b>Built-in Single-Factor Ablation Switches (<code>get_ablation_config</code>)</b></summary>
<br/>

Evaluate every architectural component cleanly under identical training recipes:
- `no_spectral` — disables the Radial 2D-FFT `SpectralMixer`
- `no_transformer` — replaces Stages 3–4 attention with pure `ConvNeXtBlock`
- `no_rope` — removes 2D Rotary Position Embeddings
- `no_se` — removes Centered Dual Channel + Spatial Squeeze-Excite
- `no_multiscale_head` — pools Stage 4 only (disables 3-scale Bi-FPN neck)
- `no_symbolic` — sets `reasoning_mode="none"`
- `linear_classifier` — replaces `CosinePrototypeClassifier` with `nn.Linear`

</details>

---

## Installation

Install PyTorch for your OS/GPU from the [official PyTorch selector](https://pytorch.org/get-started/locally/), then install `nesy-cvt`:

```bash
pip install "git+https://github.com/evanmahmud/nesy-cvt.git" "huggingface_hub>=0.30"
```

For local development, benchmarking, and report generation:

```bash
git clone https://github.com/evanmahmud/nesy-cvt.git
cd nesy-cvt
pip install -e ".[train,reports]"
```

---

## How to Use

### 1. Load Pretrained Checkpoints from Hugging Face Hub

Download any hosted checkpoint (`nano`, `tiny`, `small`, `base`, `large`, or `xl`) and run inference in evaluation mode:

```python
import torch
from nesy_cvt import load_pretrained

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_pretrained("tiny", device=device)

# RGB float tensor in [0, 1] (shape [N, 3, 32, 32] for currently hosted legacy CIFAR-100 checkpoints)
pixel_values = torch.rand(2, 3, 32, 32, device=device)
with torch.inference_mode():
    output = model(pixel_values)

print("Class IDs:", output.logits.argmax(dim=-1).tolist())
print("Superclass IDs:", output.reasoning_trace["concept_probabilities"].argmax(dim=-1).tolist())
```

<details>
<summary><b>Explicit Class API (custom repo, revision, token, or subfolder)</b></summary>

```python
from nesy_cvt import NesyCVTForImageClassification

model = NesyCVTForImageClassification.from_pretrained(
    "evanmahmud/nesy-cvt",
    subfolder="tiny",  # omit subfolder to load root XL checkpoint
).to(device).eval()
```

> **Checkpoint status:** Existing `nano/`..`xl/` weights on [Hugging Face (`evanmahmud/nesy-cvt`)](https://huggingface.co/evanmahmud/nesy-cvt) are legacy CIFAR-100 checkpoints from the initial release. Full multi-seed checkpoints for the redesigned 4-stage architecture are currently in training.

</details>

### 2. Build & Train the Current 4-Stage Architecture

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
print("Pyramid:", [f.shape for f in output.feature_maps])
print("Saliency map:", output.saliency_map.shape)     # (2, 1, 14, 14)
print("Explanation:", model.reasoner.explain_prediction(output.reasoning_trace, sample_idx=0))
```

### 3. Zero-Hook Transfer Learning & Symbolic Mode Switching

Swap only the classifier, auxiliary head, and symbolic reasoner while preserving every pretrained backbone weight:

```python
# Soft-logic visual concepts for any custom dataset (e.g., 7-class dermatology)
model.reset_classifier(num_classes=7, reasoning_mode="soft_logic", concept_dim=32)

# Explicit fine-to-coarse taxonomy (e.g., CIFAR-100 100 -> 20)
model.reset_classifier(num_classes=100, reasoning_mode="cifar100_taxonomy", concept_dim=20)

# Supervised domain attributes (e.g., CUB-200 312 binary bird attributes)
model.reset_classifier(num_classes=200, reasoning_mode="attributes", concept_dim=312)
```

---

## Benchmarks

### 3-Seed Pre-Benchmark Verification (5 Epochs · Matched Scratch Recipe · RTX 5070)

All 6 models were trained from scratch under an identical recipe across **3 seeds (`42, 43, 44`)** for **5 epochs** on a single NVIDIA GeForce RTX 5070 (11.6 GB VRAM). Metrics report `mean ± std` validation Top-1 accuracy (%):

| Model | Params (`224²`) | ImageNet-100 (`224²`) | CIFAR-100 (`32²`) | CUB-200-2011 (`224²`) | PathMNIST (`224²`) | DermaMNIST (`224²`) |
|---|---:|---:|---:|---:|---:|---:|
| **NeSy-CVT-Small** | `24.69M` | **70.13 ± 0.74** | **52.98 ± 0.65** | `11.84 ± 0.89` | **99.48 ± 0.05** | `75.60 ± 0.49` |
| **NeSy-CVT-Tiny** | `14.31M` | `68.43 ± 1.42` | `48.44 ± 0.23` | **12.20 ± 1.25** | `99.47 ± 0.09` | **75.94 ± 1.37** |
| DenseNet-121 | `7.06M` | `65.88 ± 0.65` | `47.93 ± 0.85` | `7.20 ± 0.53` | `99.37 ± 0.10` | `75.77 ± 0.50` |
| ResNet-50 | `23.71M` | `54.55 ± 1.76` | `38.48 ± 2.52` | `2.14 ± 0.51` | `99.35 ± 0.04` | `72.95 ± 1.40` |
| ConvNeXt-Tiny | `27.90M` | `45.00 ± 1.10` | `24.60 ± 1.25` | `1.57 ± 0.17` | `96.25 ± 0.60` | `69.16 ± 1.49` |
| Swin-Tiny | `27.60M` | `1.64 ± 1.10` | `20.25 ± 1.86` | `0.80 ± 0.06` | `25.45 ± 10.13` | `66.90 ± 0.00` |

> **Research Integrity Note:** These are 5-epoch early-convergence verification runs, not final full-schedule convergence results. Full-epoch multi-seed training, scaling-law runs (`Nano` → `XL`), and single-factor ablations are in progress. Legacy CIFAR-100 benchmark tables and interactive Plotly dashboards remain archived in [docs/benchmark/cifar100-taxonomy-family/](docs/benchmark/cifar100-taxonomy-family/) and [benchmark-archive-2026-12-02](https://github.com/evanmahmud/Nesy-cvt/releases/tag/benchmark-archive-2026-12-02).

<details>
<summary><b>Commands to Run Tests, Benchmarks & Hugging Face Hub Sync</b></summary>

```bash
# Run unit test suite (26 tests)
python -m unittest discover -s tests -v

# Multi-seed, multi-dataset benchmark profiler
python tools/pilot_benchmark.py \
  --epochs 5 \
  --seeds 42 43 44 \
  --datasets cifar100 imagenet100 cub200 medmnist_path medmnist_derma \
  --models nesy_cvt_tiny nesy_cvt_small densenet121 resnet50 convnext_tiny swin_t \
  --data-dir /path/to/data \
  --output-dir /path/to/results

# Update Hugging Face model card, hero banner, and architecture diagrams
python tools/update_hf_hub.py --repo-id evanmahmud/nesy-cvt
```

</details>

---

## Documentation & Resources

| Resource | Link |
|---|---|
| **Hugging Face Model Hub** | [huggingface.co/evanmahmud/nesy-cvt](https://huggingface.co/evanmahmud/nesy-cvt) |
| **Architecture Specification** | [docs/architecture.md](docs/architecture.md) |
| **Mathematical Formulation** | [docs/mathematics.md](docs/mathematics.md) |
| **Benchmark Protocol** | [docs/benchmarking.md](docs/benchmarking.md) |
| **Hugging Face Model Card Source** | [docs/huggingface_model_card.md](docs/huggingface_model_card.md) |
| **Reproducibility Checklist** | [docs/reproducibility.md](docs/reproducibility.md) |
| **Manuscript Draft & Experiment Plan** | [docs/paper_draft.md](docs/paper_draft.md) · [docs/paper_experiment_plan.md](docs/paper_experiment_plan.md) |
| **Archived Interactive Plotly Dashboard** | [plotly-interactive-html-archive.zip](https://github.com/evanmahmud/nesy-cvt/releases/download/benchmark-archive-2026-12-02/plotly-interactive-html-archive.zip) |

---

## Citation

If you use NeSy-CVT in your research, please cite this repository and the exact commit revision used:

```bibtex
@software{mahmud_nesy_cvt,
  author  = {Md Mahmudul Hoque and Dr Mahmudul Hasan},
  title   = {NeSy-CVT: Neuro-Symbolic Convolutional Vision Transformer},
  url     = {https://github.com/evanmahmud/nesy-cvt},
  note    = {Experimental research software; cite the exact commit used}
}
```

## License

Released under the [Apache License 2.0](LICENSE).
