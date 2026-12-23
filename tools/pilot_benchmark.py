#!/usr/bin/env python3
"""Multi-Dataset Benchmark & Full GPU/RAM/Time Profiler for NeSy-CVT.

Runs controlled single-split, multi-seed, or Repeated Stratified K-Fold CV benchmarks
across all 15 models (NeSy-CVT Nano/Tiny/Small/Base/Large/XL + DenseNet-121,
ResNet-50/101, ConvNeXt-Tiny/Small/Base, Swin-T/S/B) on one or more datasets:
    1. ImageNet-100  (224x224, 100 classes, soft_logic)
    2. CIFAR-100     (32x32,   100 classes / 20 coarse, cifar100_taxonomy)
    3. CUB-200-2011  (224x224, 200 classes / 312 attributes, attributes)
    4. MedMNIST+     (224x224, PathMNIST 9c & DermaMNIST 7c, soft_logic)

Logs live per-epoch metrics, step-wise warmup+cosine LR, throughput, live ETA,
GPU Utilization (avg & peak %), GPU allocated/peak/reserved VRAM, System RAM
(current & peak), best-checkpoint saving, and exact wall-clock timing.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from nesy_cvt import (
    NesyCVTForImageClassification,
    create_model,
)
from nesy_cvt.metrics import macro_f1

# Default dataset execution order: Descending size, MedMNIST+ last
DEFAULT_DATASETS = [
    "imagenet100",
    "cifar100",
    "cub200",
    "medmnist_path",
    "medmnist_derma",
]

DEFAULT_MODELS = [
    "nesy_cvt_nano",
    "nesy_cvt_tiny",
    "nesy_cvt_small",
    "nesy_cvt_base",
    "nesy_cvt_large",
    "nesy_cvt_xl",
    "densenet121",
    "resnet50",
    "resnet101",
    "convnext_tiny",
    "convnext_small",
    "convnext_base",
    "swin_t",
    "swin_s",
    "swin_b",
]

# Planned full-benchmark epoch counts (used to project full run time from pilot runs)
PLANNED_FULL_EPOCHS = {
    "imagenet100": 60,
    "cifar100": 100,
    "cub200": 100,
    "medmnist_path": 20,
    "medmnist_derma": 50,
}

# Depth-calibrated peak learning rates (prevents early gradient spikes in Base/Large/XL)
MODEL_PEAK_LR = {
    "nesy_cvt_base": 5e-4,
    "nesy_cvt_large": 3e-4,
    "nesy_cvt_xl": 3e-4,
    "convnext_small": 5e-4,
    "convnext_base": 3e-4,
    "swin_s": 5e-4,
    "swin_b": 3e-4,
}
DEFAULT_PEAK_LR = 1e-3

# RTX 5070 12 GB safe batch sizes (effective batch = batch_size * grad_accum)
BATCH_PROFILES_224 = {
    "nesy_cvt_nano": (128, 1),
    "nesy_cvt_tiny": (96, 1),
    "nesy_cvt_small": (64, 2),
    "nesy_cvt_base": (48, 2),
    "nesy_cvt_large": (32, 4),
    "nesy_cvt_xl": (16, 8),
    "densenet121": (64, 2),
    "resnet50": (64, 2),
    "resnet101": (64, 2),
    "convnext_tiny": (64, 2),
    "convnext_small": (48, 2),
    "convnext_base": (32, 4),
    "swin_t": (64, 2),
    "swin_s": (48, 2),
    "swin_b": (32, 4),
}

BATCH_PROFILES_32 = {
    "nesy_cvt_nano": (256, 1),
    "nesy_cvt_tiny": (256, 1),
    "nesy_cvt_small": (192, 1),
    "nesy_cvt_base": (128, 2),
    "nesy_cvt_large": (96, 2),
    "nesy_cvt_xl": (64, 4),
    "densenet121": (256, 1),
    "resnet50": (256, 1),
    "resnet101": (256, 1),
    "convnext_tiny": (256, 1),
    "convnext_small": (192, 1),
    "convnext_base": (128, 2),
    "swin_t": (256, 1),
    "swin_s": (192, 1),
    "swin_b": (128, 2),
}


@dataclass
class DatasetSpec:
    name: str
    image_size: int
    num_classes: int
    reasoning_mode: str
    concept_dim: int
    train_loader: DataLoader
    val_loader: DataLoader
    train_samples: int
    val_samples: int


def get_system_ram_gb() -> tuple[float, float]:
    """Return (used_gb, total_gb) from /proc/meminfo on Linux (fallback 0, 0)."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return 0.0, 0.0
    vals: dict[str, int] = {}
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            vals[parts[0][:-1]] = int(parts[1])
    total_kb = vals.get("MemTotal", 0)
    avail_kb = vals.get("MemAvailable", vals.get("MemFree", 0))
    return (total_kb - avail_kb) / (1024**2), total_kb / (1024**2)


def get_gpu_utilization_pct(device: torch.device) -> float | None:
    """Query live GPU compute utilization (%) via nvidia-smi for the active CUDA device."""
    if device.type != "cuda":
        return None
    gpu_idx = device.index if device.index is not None else torch.cuda.current_device()
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_idx}",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return None


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stratified_kfold_indices(
    labels: list[int],
    *,
    num_folds: int,
    fold_idx: int,
    split_seed: int,
) -> tuple[list[int], list[int]]:
    """Deterministic Stratified K-Fold split (1-indexed fold_idx in 1..num_folds)."""
    if num_folds < 2:
        raise ValueError(f"num_folds must be >= 2, got {num_folds}")
    if not (1 <= fold_idx <= num_folds):
        raise ValueError(f"fold_idx must be in 1..{num_folds}, got {fold_idx}")

    by_class: dict[int, list[int]] = {}
    for idx, lbl in enumerate(labels):
        by_class.setdefault(int(lbl), []).append(idx)

    rng = random.Random(split_seed)
    folds: list[list[int]] = [[] for _ in range(num_folds)]
    for cls in sorted(by_class):
        cls_indices = list(by_class[cls])
        rng.shuffle(cls_indices)
        for pos, sample_idx in enumerate(cls_indices):
            folds[pos % num_folds].append(sample_idx)

    val_idx = sorted(folds[fold_idx - 1])
    train_idx = sorted(i for k, bucket in enumerate(folds) if k != (fold_idx - 1) for i in bucket)
    return train_idx, val_idx


def collect_hardware_env(device: torch.device) -> dict[str, Any]:
    ram_used, ram_total = get_system_ram_gb()
    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        pass
    gpu_props = (
        torch.cuda.get_device_properties(device) if device.type == "cuda" else None
    )
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_sha,
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "cpu_count": os.cpu_count(),
        "ram_total_gb": round(ram_total, 2),
        "ram_used_at_start_gb": round(ram_used, 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "gpu_name": gpu_props.name if gpu_props else "CPU",
        "gpu_vram_total_gb": round(gpu_props.total_memory / (1024**3), 2) if gpu_props else 0.0,
        "bf16_supported": bool(device.type == "cuda" and torch.cuda.is_bf16_supported()),
    }


class RAMCachedDataset(Dataset):
    """Caches decoded samples in the 64 GB host RAM to eliminate disk I/O."""

    def __init__(self, base: Dataset, transform=None):
        self.items = [base[i] for i in range(len(base))]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        item = self.items[idx]
        if self.transform is None:
            return item
        if len(item) == 2:
            img, label = item
            return self.transform(img), label
        img, label, concepts = item
        return self.transform(img), label, concepts


class TransformSubset(Dataset):
    """Applies a fold-specific transform to a subset of an untransformed base dataset."""

    def __init__(self, base: Dataset, indices: list[int], transform=None):
        self.base = base
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        item = self.base[self.indices[idx]]
        if self.transform is None:
            return item
        if len(item) == 2:
            img, label = item
            return self.transform(img), label
        img, label, concepts = item
        return self.transform(img), label, concepts


class CUB200Dataset(Dataset):
    """CUB-200-2011 dataset with 200 bird classes and 312 binary visual attributes."""

    def __init__(self, root: Path, split: str = "train", transform=None):
        from PIL import Image

        self.root = root
        self.transform = transform
        self._open = Image.open

        images_txt = root / "images.txt"
        labels_txt = root / "image_class_labels.txt"
        split_txt = root / "train_test_split.txt"
        attr_txt = root / "attributes" / "image_attribute_labels.txt"

        if not images_txt.exists():
            raise FileNotFoundError(
                f"CUB-200-2011 not found at {root}. Expected {images_txt}."
            )

        id_to_path: dict[int, Path] = {}
        for line in images_txt.read_text(encoding="utf-8").splitlines():
            img_id, rel = line.split(maxsplit=1)
            id_to_path[int(img_id)] = root / "images" / rel.strip()

        id_to_label: dict[int, int] = {}
        for line in labels_txt.read_text(encoding="utf-8").splitlines():
            img_id, cls_id = line.split()
            id_to_label[int(img_id)] = int(cls_id) - 1  # 0..199

        target_flag = 1 if split == "train" else 0
        selected_ids = []
        for line in split_txt.read_text(encoding="utf-8").splitlines():
            img_id, is_train = line.split()
            if int(is_train) == target_flag:
                selected_ids.append(int(img_id))

        # Parse 312 binary attributes per image
        self.attrs: dict[int, torch.Tensor] = {}
        selected_set = set(selected_ids)
        if attr_txt.exists():
            for line in attr_txt.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 3:
                    continue
                img_id = int(parts[0])
                if img_id not in selected_set:
                    continue
                attr_id = int(parts[1]) - 1
                present = float(parts[2])
                vec = self.attrs.get(img_id)
                if vec is None:
                    vec = torch.zeros(312, dtype=torch.float32)
                    self.attrs[img_id] = vec
                if 0 <= attr_id < 312:
                    vec[attr_id] = present

        self.samples = [(img_id, id_to_path[img_id], id_to_label[img_id]) for img_id in selected_ids]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_id, path, label = self.samples[idx]
        with self._open(path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        concept_vec = self.attrs.get(img_id, torch.zeros(312, dtype=torch.float32))
        return img, label, concept_vec


class MedMNISTWrapper(Dataset):
    """Wraps MedMNIST+ 224x224 datasets into (tensor, int_label) tuples."""

    def __init__(self, base: Dataset):
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        img, target = self.base[idx]
        label = int(target.squeeze().item()) if hasattr(target, "squeeze") else int(target)
        return img, label


def build_transforms(image_size: int):
    from torchvision import transforms as T

    if image_size <= 32:
        cifar_norm = T.Normalize(mean=(0.5071, 0.4867, 0.4408), std=(0.2675, 0.2565, 0.2761))
        train_tf = T.Compose(
            [
                T.RandomCrop(image_size, padding=4),
                T.RandomHorizontalFlip(),
                T.AutoAugment(T.AutoAugmentPolicy.CIFAR10),
                T.ToTensor(),
                cifar_norm,
            ]
        )
        val_tf = T.Compose([T.ToTensor(), cifar_norm])
    else:
        train_tf = T.Compose(
            [
                T.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
                T.RandomHorizontalFlip(),
                T.RandAugment(num_ops=2, magnitude=9),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        val_tf = T.Compose(
            [
                T.Resize(int(image_size * 256 / 224)),
                T.CenterCrop(image_size),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
    return train_tf, val_tf


def load_dataset_spec(
    dataset_name: str,
    *,
    data_dir: Path,
    imagenet100_dir: Path | None,
    cub200_dir: Path | None,
    batch_size: int,
    num_workers: int,
    ram_cache: bool,
    num_folds: int = 1,
    fold_idx: int = 1,
    split_seed: int = 42,
) -> DatasetSpec:
    from torchvision import datasets

    loader_kw: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": False,
    }
    if num_workers > 0:
        loader_kw["prefetch_factor"] = 2
        if hasattr(os, "fork"):
            loader_kw["multiprocessing_context"] = "fork"

    if dataset_name == "imagenet100":
        root = imagenet100_dir or (data_dir / "imagenet100")
        if not (root / "train").exists():
            raise FileNotFoundError(
                f"ImageNet-100 not found at {root}/train. "
                "Place ImageNet-100 as ImageFolder (train/ & val/) and pass --imagenet100-dir."
            )
        train_tf, val_tf = build_transforms(224)
        if num_folds > 1:
            tr_full_aug = datasets.ImageFolder(root / "train", transform=train_tf)
            tr_full_eval = datasets.ImageFolder(root / "train", transform=val_tf)
            tr_idx, va_idx = stratified_kfold_indices(
                list(tr_full_aug.targets), num_folds=num_folds, fold_idx=fold_idx, split_seed=split_seed
            )
            tr_ds: Dataset = Subset(tr_full_aug, tr_idx)
            va_ds: Dataset = Subset(tr_full_eval, va_idx)
            num_classes = len(tr_full_aug.classes)
        else:
            val_folder = root / "val" if (root / "val").exists() else root / "val.X"
            tr_ds = datasets.ImageFolder(root / "train", transform=train_tf)
            va_ds = datasets.ImageFolder(val_folder, transform=val_tf)
            num_classes = len(tr_ds.classes)
        return DatasetSpec(
            name="imagenet100",
            image_size=224,
            num_classes=num_classes,
            reasoning_mode="soft_logic",
            concept_dim=64,
            train_loader=DataLoader(tr_ds, shuffle=True, drop_last=True, **loader_kw),
            val_loader=DataLoader(va_ds, shuffle=False, **loader_kw),
            train_samples=len(tr_ds),
            val_samples=len(va_ds),
        )

    if dataset_name == "cifar100":
        train_tf, val_tf = build_transforms(32)
        if num_folds > 1:
            tr_full_aug = datasets.CIFAR100(root=data_dir / "cifar100", train=True, download=True, transform=train_tf)
            tr_full_eval = datasets.CIFAR100(root=data_dir / "cifar100", train=True, download=True, transform=val_tf)
            tr_idx, va_idx = stratified_kfold_indices(
                list(tr_full_aug.targets), num_folds=num_folds, fold_idx=fold_idx, split_seed=split_seed
            )
            tr_ds = Subset(tr_full_aug, tr_idx)
            va_ds = Subset(tr_full_eval, va_idx)
        else:
            tr_ds = datasets.CIFAR100(root=data_dir / "cifar100", train=True, download=True, transform=train_tf)
            va_ds = datasets.CIFAR100(root=data_dir / "cifar100", train=False, download=True, transform=val_tf)
        return DatasetSpec(
            name="cifar100",
            image_size=32,
            num_classes=100,
            reasoning_mode="cifar100_taxonomy",
            concept_dim=20,
            train_loader=DataLoader(tr_ds, shuffle=True, drop_last=True, **loader_kw),
            val_loader=DataLoader(va_ds, shuffle=False, **loader_kw),
            train_samples=len(tr_ds),
            val_samples=len(va_ds),
        )

    if dataset_name == "cub200":
        root = cub200_dir or (data_dir / "CUB_200_2011")
        train_tf, val_tf = build_transforms(224)
        if num_folds > 1:
            tr_raw = CUB200Dataset(root, split="train", transform=None)
            labels = [lbl for _, _, lbl in tr_raw.samples]
            tr_idx, va_idx = stratified_kfold_indices(
                labels, num_folds=num_folds, fold_idx=fold_idx, split_seed=split_seed
            )
            shared_base: Dataset = RAMCachedDataset(tr_raw, transform=None) if ram_cache else tr_raw
            tr_ds = TransformSubset(shared_base, tr_idx, transform=train_tf)
            va_ds = TransformSubset(shared_base, va_idx, transform=val_tf)
        else:
            if ram_cache:
                tr_base = CUB200Dataset(root, split="train", transform=None)
                va_base = CUB200Dataset(root, split="test", transform=None)
                tr_ds = RAMCachedDataset(tr_base, transform=train_tf)
                va_ds = RAMCachedDataset(va_base, transform=val_tf)
            else:
                tr_ds = CUB200Dataset(root, split="train", transform=train_tf)
                va_ds = CUB200Dataset(root, split="test", transform=val_tf)
        return DatasetSpec(
            name="cub200",
            image_size=224,
            num_classes=200,
            reasoning_mode="attributes",
            concept_dim=312,
            train_loader=DataLoader(tr_ds, shuffle=True, drop_last=True, **loader_kw),
            val_loader=DataLoader(va_ds, shuffle=False, **loader_kw),
            train_samples=len(tr_ds),
            val_samples=len(va_ds),
        )

    if dataset_name in {"medmnist_path", "medmnist_derma"}:
        try:
            import medmnist
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "MedMNIST+ requires `pip install medmnist`."
            ) from exc
        from torchvision import transforms as T

        cls_cls = medmnist.PathMNIST if dataset_name == "medmnist_path" else medmnist.DermaMNIST
        num_classes = 9 if dataset_name == "medmnist_path" else 7
        med_root = data_dir / "medmnist"
        med_root.mkdir(parents=True, exist_ok=True)
        train_tf = T.Compose(
            [
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomRotation(15),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        val_tf = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        if num_folds > 1:
            tr_raw_aug = cls_cls(split="train", size=224, as_rgb=True, download=True, root=str(med_root), transform=train_tf)
            tr_raw_eval = cls_cls(split="train", size=224, as_rgb=True, download=True, root=str(med_root), transform=val_tf)
            labels = [int(y) for y in tr_raw_aug.labels.squeeze().tolist()]
            tr_idx, va_idx = stratified_kfold_indices(
                labels, num_folds=num_folds, fold_idx=fold_idx, split_seed=split_seed
            )
            tr_ds = Subset(MedMNISTWrapper(tr_raw_aug), tr_idx)
            va_ds = Subset(MedMNISTWrapper(tr_raw_eval), va_idx)
        else:
            tr_ds = MedMNISTWrapper(
                cls_cls(split="train", size=224, as_rgb=True, download=True, root=str(med_root), transform=train_tf)
            )
            va_ds = MedMNISTWrapper(
                cls_cls(split="val", size=224, as_rgb=True, download=True, root=str(med_root), transform=val_tf)
            )
        return DatasetSpec(
            name=dataset_name,
            image_size=224,
            num_classes=num_classes,
            reasoning_mode="soft_logic",
            concept_dim=32,
            train_loader=DataLoader(tr_ds, shuffle=True, drop_last=True, **loader_kw),
            val_loader=DataLoader(va_ds, shuffle=False, **loader_kw),
            train_samples=len(tr_ds),
            val_samples=len(va_ds),
        )

    raise ValueError(f"Unsupported dataset: {dataset_name!r}")


def build_model_for_pilot(model_name: str, spec: DatasetSpec) -> nn.Module:
    if model_name.startswith("nesy_cvt_"):
        size = model_name.removeprefix("nesy_cvt_")
        return create_model(
            size,
            num_classes=spec.num_classes,
            image_size=spec.image_size,
            reasoning_mode=spec.reasoning_mode,
            concept_dim=spec.concept_dim,
            label_smoothing=0.1,
        )

    from torchvision import models

    if model_name == "resnet50":
        m = models.resnet50(weights=None, num_classes=spec.num_classes)
        if spec.image_size <= 32:
            m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            m.maxpool = nn.Identity()
        return m
    if model_name == "resnet101":
        m = models.resnet101(weights=None, num_classes=spec.num_classes)
        if spec.image_size <= 32:
            m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            m.maxpool = nn.Identity()
        return m
    if model_name == "densenet121":
        m = models.densenet121(weights=None, num_classes=spec.num_classes)
        if spec.image_size <= 32:
            m.features.conv0 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            m.features.pool0 = nn.Identity()
        return m
    if model_name == "convnext_tiny":
        return models.convnext_tiny(weights=None, num_classes=spec.num_classes)
    if model_name == "convnext_small":
        return models.convnext_small(weights=None, num_classes=spec.num_classes)
    if model_name == "convnext_base":
        return models.convnext_base(weights=None, num_classes=spec.num_classes)
    if model_name == "swin_t":
        return models.swin_t(weights=None, num_classes=spec.num_classes)
    if model_name == "swin_s":
        return models.swin_s(weights=None, num_classes=spec.num_classes)
    if model_name == "swin_b":
        return models.swin_b(weights=None, num_classes=spec.num_classes)
    raise ValueError(f"Unknown model: {model_name!r}")


def make_param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim <= 1
            or name.endswith(".bias")
            or "norm" in name
            or "gamma" in name
            or "logit_scale" in name
            or "proto_weight" in name
        ):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_fraction: float,
    min_lr_ratio: float = 0.01,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Step-wise linear warmup followed by cosine decay down to min_lr_ratio."""
    total_steps = max(total_steps, 1)
    warmup_steps = int(round(total_steps * max(0.0, min(warmup_fraction, 0.5))))
    if warmup_fraction > 0.0 and total_steps >= 4:
        warmup_steps = max(1, warmup_steps)

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def save_best_checkpoint(
    *,
    ckpt_dir: Path,
    model: nn.Module,
    model_name: str,
    spec: DatasetSpec,
    seed: int,
    fold: int,
    metrics: dict[str, Any],
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(model, NesyCVTForImageClassification) and hasattr(model, "config"):
        cfg_dict = model.config.to_dict() if hasattr(model.config, "to_dict") else vars(model.config)
    else:
        cfg_dict = {
            "model_name": model_name,
            "dataset": spec.name,
            "image_size": spec.image_size,
            "num_classes": spec.num_classes,
            "seed": seed,
            "fold": fold,
        }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
    torch.save(model.state_dict(), ckpt_dir / "pytorch_model.bin")
    (ckpt_dir / "best_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def _write_incremental_outputs(
    output_dir: Path,
    rows: list[dict[str, Any]],
    all_history: list[dict[str, Any]],
) -> None:
    (output_dir / "pilot_summary.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "history_all.json").write_text(
        json.dumps(all_history, indent=2) + "\n", encoding="utf-8"
    )
    if all_history:
        with (output_dir / "history_all.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_history[0].keys()))
            writer.writeheader()
            writer.writerows(all_history)
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    if ok_rows:
        with (output_dir / "pilot_summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(ok_rows[0].keys()))
            writer.writeheader()
            writer.writerows(ok_rows)


def run_pilot_pair(
    *,
    dataset_name: str,
    model_name: str,
    epochs: int,
    seed: int,
    data_dir: Path,
    imagenet100_dir: Path | None,
    cub200_dir: Path | None,
    num_workers: int,
    ram_cache: bool,
    device: torch.device,
    num_folds: int = 1,
    fold_idx: int = 1,
    warmup_fraction: float = 0.1,
    save_checkpoints: bool = False,
    output_dir: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    run_seed = seed * 100 + fold_idx if num_folds > 1 else seed
    set_seed(run_seed)
    is_low_res = dataset_name == "cifar100"
    profiles = BATCH_PROFILES_32 if is_low_res else BATCH_PROFILES_224
    batch_size, grad_accum = profiles.get(model_name, (64, 1))

    spec = load_dataset_spec(
        dataset_name,
        data_dir=data_dir,
        imagenet100_dir=imagenet100_dir,
        cub200_dir=cub200_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        ram_cache=ram_cache,
        num_folds=num_folds,
        fold_idx=fold_idx,
        split_seed=seed,
    )

    model = build_model_for_pilot(model_name, spec).to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    is_nesy = isinstance(model, NesyCVTForImageClassification)

    peak_lr = MODEL_PEAK_LR.get(model_name, DEFAULT_PEAK_LR)
    optimizer = torch.optim.AdamW(make_param_groups(model, weight_decay=0.05), lr=peak_lr)
    steps_per_epoch = max(1, math.ceil(len(spec.train_loader) / grad_accum))
    total_opt_steps = steps_per_epoch * max(epochs, 1)
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        total_steps=total_opt_steps,
        warmup_fraction=warmup_fraction,
    )

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    fold_tag = f" | fold={fold_idx}/{num_folds}" if num_folds > 1 else ""
    print(
        f"\n{'=' * 116}\n"
        f"DATASET: {spec.name.upper()} ({spec.image_size}x{spec.image_size}, "
        f"{spec.num_classes} cls, train={spec.train_samples:,}, val={spec.val_samples:,}) | "
        f"MODEL: {model_name} ({params_m:.2f}M) | bs={batch_size}x{grad_accum} | "
        f"lr={peak_lr:.0e} | warmup={warmup_fraction:.0%} | seed={seed}{fold_tag}\n"
        f"{'=' * 116}",
        flush=True,
    )

    run_t0 = time.perf_counter()
    epoch_times: list[float] = []
    epoch_speeds: list[float] = []
    epoch_ram_samples: list[float] = []
    all_gpu_util_samples: list[float] = []
    history_rows: list[dict[str, Any]] = []

    last_val_top1 = 0.0
    last_val_f1 = 0.0
    best_val_top1 = -1.0
    best_val_f1 = 0.0
    best_epoch = 0
    peak_vram_gb = 0.0
    peak_reserved_gb = 0.0
    peak_ram_gb = 0.0

    num_batches = len(spec.train_loader)
    sample_interval = max(1, num_batches // 4)

    for epoch in range(1, epochs + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        samples_seen = 0
        epoch_gpu_utils: list[float] = []

        for step, batch in enumerate(spec.train_loader, 1):
            if len(batch) == 3:
                x, y, concepts = batch
                concepts = concepts.to(device, non_blocking=True)
            else:
                x, y = batch
                concepts = None
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                if is_nesy:
                    out = model(x, labels=y, concept_targets=concepts)
                    loss = out.loss
                else:
                    logits = model(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=0.1)
                scaled_loss = loss / grad_accum

            scaled_loss.backward()
            if step % grad_accum == 0 or step == num_batches:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % sample_interval == 0 or step == num_batches:
                util = get_gpu_utilization_pct(device)
                if util is not None:
                    epoch_gpu_utils.append(util)
                    all_gpu_util_samples.append(util)
                ram_now, _ = get_system_ram_gb()
                if ram_now > 0.0:
                    peak_ram_gb = max(peak_ram_gb, ram_now)

            bs = y.shape[0]
            running_loss += float(loss.detach().cpu()) * bs
            samples_seen += bs

        # Validation pass
        model.eval()
        preds_all: list[int] = []
        labels_all: list[int] = []
        with torch.inference_mode():
            for batch in spec.val_loader:
                x, y = batch[0].to(device, non_blocking=True), batch[1]
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    out = model(x)
                    logits = out.logits if hasattr(out, "logits") else out
                preds_all.extend(logits.argmax(dim=-1).cpu().tolist())
                labels_all.extend(y.tolist())

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        epoch_times.append(elapsed)
        run_elapsed_s = time.perf_counter() - run_t0

        correct = sum(int(p == t) for p, t in zip(preds_all, labels_all))
        val_top1 = correct / max(len(labels_all), 1)
        val_f1 = macro_f1(preds_all, labels_all, num_classes=spec.num_classes)
        last_val_top1, last_val_f1 = val_top1, val_f1

        is_best = val_top1 > best_val_top1
        if is_best:
            best_val_top1 = val_top1
            best_val_f1 = val_f1
            best_epoch = epoch

        img_s = samples_seen / max(elapsed, 1e-6)
        epoch_speeds.append(img_s)
        avg_loss = running_loss / max(samples_seen, 1)
        current_lr = optimizer.param_groups[0]["lr"]

        if device.type == "cuda":
            alloc_gb = torch.cuda.memory_allocated(device) / (1024**3)
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            res_gb = torch.cuda.max_memory_reserved(device) / (1024**3)
        else:
            alloc_gb = peak_gb = res_gb = 0.0
        peak_vram_gb = max(peak_vram_gb, peak_gb)
        peak_reserved_gb = max(peak_reserved_gb, res_gb)

        gpu_util_avg = sum(epoch_gpu_utils) / len(epoch_gpu_utils) if epoch_gpu_utils else 0.0
        gpu_util_peak = max(epoch_gpu_utils) if epoch_gpu_utils else 0.0

        ram_used_gb, ram_total_gb = get_system_ram_gb()
        epoch_ram_samples.append(ram_used_gb)
        peak_ram_gb = max(peak_ram_gb, ram_used_gb)

        avg_ep_so_far = sum(epoch_times) / len(epoch_times)
        eta_min = (avg_ep_so_far * max(0, epochs - epoch)) / 60.0

        if save_checkpoints and is_best and output_dir is not None:
            run_sub = f"seed_{seed}_fold_{fold_idx}" if num_folds > 1 else f"seed_{seed}"
            ckpt_dir = output_dir / "checkpoints" / dataset_name / model_name / run_sub
            save_best_checkpoint(
                ckpt_dir=ckpt_dir,
                model=model,
                model_name=model_name,
                spec=spec,
                seed=seed,
                fold=fold_idx,
                metrics={
                    "dataset": dataset_name,
                    "model": model_name,
                    "seed": seed,
                    "fold": fold_idx,
                    "num_folds": num_folds,
                    "best_epoch": best_epoch,
                    "best_val_top1_pct": round(best_val_top1 * 100.0, 3),
                    "best_val_macro_f1_pct": round(best_val_f1 * 100.0, 3),
                    "params_m": round(params_m, 3),
                    "peak_vram_gb": round(peak_vram_gb, 3),
                    "peak_ram_gb": round(peak_ram_gb, 2),
                },
            )

        history_rows.append(
            {
                "dataset": dataset_name,
                "model": model_name,
                "seed": seed,
                "fold": fold_idx,
                "epoch": epoch,
                "lr": round(current_lr, 7),
                "train_loss": round(avg_loss, 5),
                "val_top1_pct": round(val_top1 * 100.0, 3),
                "val_macro_f1_pct": round(val_f1 * 100.0, 3),
                "best_val_top1_pct": round(best_val_top1 * 100.0, 3),
                "epoch_s": round(elapsed, 2),
                "run_elapsed_s": round(run_elapsed_s, 1),
                "eta_min": round(eta_min, 2),
                "img_per_s": round(img_s, 1),
                "gpu_util_avg_pct": round(gpu_util_avg, 1),
                "gpu_util_peak_pct": round(gpu_util_peak, 1),
                "gpu_alloc_gb": round(alloc_gb, 3),
                "gpu_peak_gb": round(peak_gb, 3),
                "gpu_reserved_gb": round(res_gb, 3),
                "ram_used_gb": round(ram_used_gb, 2),
                "ram_peak_gb": round(peak_ram_gb, 2),
                "ram_total_gb": round(ram_total_gb, 2),
            }
        )

        best_marker = "*" if is_best else " "
        print(
            f"  Ep {epoch:>3}/{epochs}{best_marker}| loss={avg_loss:.4f} | "
            f"val_top1={val_top1 * 100:5.2f}% (best={best_val_top1 * 100:5.2f}%) | "
            f"mF1={val_f1 * 100:5.2f}% | {elapsed:6.1f}s ({img_s:5.0f}/s) ETA={eta_min:5.1f}m | "
            f"GPU={gpu_util_avg:4.0f}%/{gpu_util_peak:3.0f}% pk={peak_gb:4.2f}G | "
            f"RAM={ram_used_gb:4.1f}G (pk={peak_ram_gb:4.1f}/{ram_total_gb:2.0f}G)",
            flush=True,
        )

    total_run_s = time.perf_counter() - run_t0
    avg_epoch_s = sum(epoch_times) / max(len(epoch_times), 1)
    avg_img_per_s = sum(epoch_speeds) / max(len(epoch_speeds), 1)
    avg_gpu_util_pct = sum(all_gpu_util_samples) / len(all_gpu_util_samples) if all_gpu_util_samples else 0.0
    peak_gpu_util_pct = max(all_gpu_util_samples) if all_gpu_util_samples else 0.0
    avg_ram_gb = sum(epoch_ram_samples) / len(epoch_ram_samples) if epoch_ram_samples else 0.0

    planned_ep = PLANNED_FULL_EPOCHS.get(dataset_name, 100)
    est_1seed_hr = (avg_epoch_s * planned_ep) / 3600.0
    est_3seed_hr = est_1seed_hr * 3.0

    del model, optimizer, scheduler, spec
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    summary_row = {
        "dataset": dataset_name,
        "model": model_name,
        "seed": seed,
        "fold": fold_idx,
        "num_folds": num_folds,
        "params_m": round(params_m, 3),
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "peak_lr": peak_lr,
        "pilot_epochs": epochs,
        "total_run_s": round(total_run_s, 1),
        "total_run_min": round(total_run_s / 60.0, 2),
        "avg_epoch_s": round(avg_epoch_s, 2),
        "avg_img_per_s": round(avg_img_per_s, 1),
        "val_top1_pct": round(last_val_top1 * 100.0, 2),
        "val_macro_f1_pct": round(last_val_f1 * 100.0, 2),
        "best_val_top1_pct": round(best_val_top1 * 100.0, 2),
        "best_val_macro_f1_pct": round(best_val_f1 * 100.0, 2),
        "best_epoch": best_epoch,
        "avg_gpu_util_pct": round(avg_gpu_util_pct, 1),
        "peak_gpu_util_pct": round(peak_gpu_util_pct, 1),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "peak_reserved_gb": round(peak_reserved_gb, 3),
        "avg_ram_gb": round(avg_ram_gb, 2),
        "peak_ram_gb": round(peak_ram_gb, 2),
        "planned_full_epochs": planned_ep,
        "est_1seed_hours": round(est_1seed_hr, 2),
        "est_3seed_hours": round(est_3seed_hr, 2),
        "status": "ok",
    }
    return summary_row, history_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-dataset benchmark & GPU/RAM/Time profiler for NeSy-CVT."
    )
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--imagenet100-dir", type=Path, default=None)
    parser.add_argument("--cub200-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results/pilot-2epoch"))
    parser.add_argument("--num-workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--ram-cache", action="store_true", help="Cache small datasets in 64 GB RAM")
    parser.add_argument("--warmup-fraction", type=float, default=0.1, help="Fraction of total optimizer steps for linear LR warmup")
    parser.add_argument("--save-checkpoints", action="store_true", help="Save best validation checkpoint per (dataset, model, seed, fold)")
    parser.add_argument("--num-folds", type=int, default=1, help="Stratified K-Fold count (1 = official train/val split; 5 = 5-fold CV)")
    parser.add_argument("--folds", type=int, nargs="+", default=None, help="Specific 1-indexed folds to run (e.g. --folds 1 2 3 4 5)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Run multiple seeds and aggregate Mean +/- Std")
    args = parser.parse_args()

    seeds = args.seeds if args.seeds else [args.seed]
    num_folds = max(1, args.num_folds)
    fold_list = args.folds if args.folds else list(range(1, num_folds + 1))

    set_seed(seeds[0])
    try:
        torch.multiprocessing.set_sharing_strategy("file_system")
    except RuntimeError:
        pass
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suite_t0 = time.perf_counter()

    hw_env = collect_hardware_env(device)
    (args.output_dir / "hardware_env.json").write_text(
        json.dumps(hw_env, indent=2) + "\n", encoding="utf-8"
    )
    cv_desc = f"{num_folds}-Fold Stratified CV (folds={fold_list})" if num_folds > 1 else "Official Split"
    print(
        f"NeSy-CVT Benchmark Profiler | Device: {hw_env['gpu_name']} ({hw_env['gpu_vram_total_gb']:.1f} GB) | "
        f"System RAM: {hw_env['ram_used_at_start_gb']:.1f}/{hw_env['ram_total_gb']:.0f} GB | Workers: {args.num_workers}\n"
        f"Dataset order: {args.datasets}\nModels ({len(args.models)}): {args.models}\n"
        f"Protocol: {cv_desc} | Seeds: {seeds} | Epochs: {args.epochs} | "
        f"Warmup: {args.warmup_fraction:.0%} | Save ckpts: {args.save_checkpoints}",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    all_history: list[dict[str, Any]] = []
    for ds_name in args.datasets:
        dataset_missing = False
        for model_name in args.models:
            for seed in seeds:
                for fold_idx in fold_list:
                    try:
                        row, hist = run_pilot_pair(
                            dataset_name=ds_name,
                            model_name=model_name,
                            epochs=args.epochs,
                            seed=seed,
                            data_dir=args.data_dir,
                            imagenet100_dir=args.imagenet100_dir,
                            cub200_dir=args.cub200_dir,
                            num_workers=args.num_workers,
                            ram_cache=args.ram_cache,
                            device=device,
                            num_folds=num_folds,
                            fold_idx=fold_idx,
                            warmup_fraction=args.warmup_fraction,
                            save_checkpoints=args.save_checkpoints,
                            output_dir=args.output_dir,
                        )
                        all_history.extend(hist)
                    except FileNotFoundError as exc:
                        print(f"  [SKIP DATASET] {ds_name}: {exc}", flush=True)
                        rows.append({
                            "dataset": ds_name,
                            "model": model_name,
                            "seed": seed,
                            "fold": fold_idx,
                            "status": f"missing: {exc}",
                        })
                        dataset_missing = True
                        break
                    except RuntimeError as exc:
                        print(
                            f"  [SKIP] {ds_name} / {model_name} (seed={seed}, fold={fold_idx}): {exc}",
                            flush=True,
                        )
                        row = {
                            "dataset": ds_name,
                            "model": model_name,
                            "seed": seed,
                            "fold": fold_idx,
                            "status": f"error: {exc}",
                        }
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    rows.append(row)
                    _write_incremental_outputs(args.output_dir, rows, all_history)
                if dataset_missing:
                    break
            if dataset_missing:
                break

    suite_elapsed_s = time.perf_counter() - suite_t0
    suite_elapsed_hr = suite_elapsed_s / 3600.0
    _write_incremental_outputs(args.output_dir, rows, all_history)

    ok_rows = [r for r in rows if r.get("status") == "ok"]
    if ok_rows:
        import statistics

        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for r in ok_rows:
            grouped.setdefault((r["dataset"], r["model"]), []).append(r)

        if len(seeds) * len(fold_list) > 1:
            agg_rows: list[dict[str, Any]] = []
            print(
                f"\n{'=' * 116}\n"
                f"AGGREGATED LEADERBOARD (seeds={seeds}, folds={fold_list}, runs/model={len(seeds) * len(fold_list)})\n"
                f"{'=' * 116}",
                flush=True,
            )
            for (ds, mdl), grp in sorted(
                grouped.items(),
                key=lambda kv: (kv[0][0], -statistics.mean(x["best_val_top1_pct"] for x in kv[1])),
            ):
                t1 = [x["val_top1_pct"] for x in grp]
                bt1 = [x["best_val_top1_pct"] for x in grp]
                f1 = [x["val_macro_f1_pct"] for x in grp]
                bf1 = [x["best_val_macro_f1_pct"] for x in grp]
                ep_s = [x["avg_epoch_s"] for x in grp]
                run_min = [x["total_run_min"] for x in grp]
                gpu_avg = [x["avg_gpu_util_pct"] for x in grp]
                gpu_pk = [x["peak_gpu_util_pct"] for x in grp]
                vram = [x["peak_vram_gb"] for x in grp]
                ram_avg = [x["avg_ram_gb"] for x in grp]
                ram_pk = [x["peak_ram_gb"] for x in grp]
                agg = {
                    "dataset": ds,
                    "model": mdl,
                    "n_runs": len(grp),
                    "n_seeds": len(set(x["seed"] for x in grp)),
                    "n_folds": len(set(x["fold"] for x in grp)),
                    "params_m": grp[0]["params_m"],
                    "best_val_top1_mean": round(statistics.mean(bt1), 2),
                    "best_val_top1_std": round(statistics.stdev(bt1), 2) if len(bt1) > 1 else 0.0,
                    "val_top1_mean": round(statistics.mean(t1), 2),
                    "val_top1_std": round(statistics.stdev(t1), 2) if len(t1) > 1 else 0.0,
                    "best_val_mF1_mean": round(statistics.mean(bf1), 2),
                    "best_val_mF1_std": round(statistics.stdev(bf1), 2) if len(bf1) > 1 else 0.0,
                    "val_mF1_mean": round(statistics.mean(f1), 2),
                    "val_mF1_std": round(statistics.stdev(f1), 2) if len(f1) > 1 else 0.0,
                    "avg_epoch_s": round(statistics.mean(ep_s), 2),
                    "total_time_min": round(sum(run_min), 2),
                    "avg_gpu_util_pct": round(statistics.mean(gpu_avg), 1),
                    "peak_gpu_util_pct": round(max(gpu_pk), 1),
                    "peak_vram_gb": round(max(vram), 3),
                    "avg_ram_gb": round(statistics.mean(ram_avg), 2),
                    "peak_ram_gb": round(max(ram_pk), 2),
                }
                agg_rows.append(agg)
                print(
                    f"  {ds:14s} | {mdl:15s} ({agg['params_m']:6.2f}M) | "
                    f"Best Top-1: {agg['best_val_top1_mean']:5.2f}±{agg['best_val_top1_std']:4.2f}% | "
                    f"mF1: {agg['best_val_mF1_mean']:5.2f}±{agg['best_val_mF1_std']:4.2f}% | "
                    f"{agg['total_time_min']:6.1f}m | GPU={agg['avg_gpu_util_pct']:4.0f}%/{agg['peak_gpu_util_pct']:3.0f}% "
                    f"VRAM={agg['peak_vram_gb']:4.2f}G | RAM={agg['avg_ram_gb']:4.1f}/{agg['peak_ram_gb']:4.1f}G",
                    flush=True,
                )
            (args.output_dir / "multi_seed_summary.json").write_text(
                json.dumps(agg_rows, indent=2) + "\n", encoding="utf-8"
            )
            with (args.output_dir / "multi_seed_summary.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
                writer.writeheader()
                writer.writerows(agg_rows)

        # Export Q1 publication figures (300 DPI PNG + vector PDF) and LaTeX/Markdown tables
        tools_dir = str(Path(__file__).resolve().parent)
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from q1_plots import export_q1_artifacts

        vram_limit = hw_env["gpu_vram_total_gb"] or 12.0
        figs = export_q1_artifacts(
            output_dir=args.output_dir,
            ok_rows=ok_rows,
            history_rows=all_history,
            vram_limit_gb=vram_limit,
        )

        # De-duplicated per-(dataset, model) projections so multi-seed/fold runs don't multiply totals
        total_1run_hr = sum(statistics.mean(x["est_1seed_hours"] for x in grp) for grp in grouped.values())
        max_vram = max(r["peak_vram_gb"] for r in ok_rows)
        max_ram = max(r["peak_ram_gb"] for r in ok_rows)
        avg_gpu = statistics.mean(r["avg_gpu_util_pct"] for r in ok_rows)
        max_gpu = max(r["peak_gpu_util_pct"] for r in ok_rows)
        print(
            f"\n{'=' * 116}\n"
            f"BENCHMARK COMPLETE ({len(ok_rows)}/{len(rows)} succeeded) | "
            f"Actual Wall Time: {suite_elapsed_hr:.2f} hrs ({suite_elapsed_s / 60.0:.1f} min)\n"
            f"GPU Util: avg={avg_gpu:.1f}% peak={max_gpu:.1f}% | "
            f"Max Peak VRAM: {max_vram:.2f} GB | Max Peak RAM: {max_ram:.1f} GB\n"
            f"Projected Planned Full Run (1 run): {total_1run_hr:.1f} hrs | "
            f"(2x5 CV): {total_1run_hr * 10.0:.1f} hrs\n"
            f"Q1 Stats:   {args.output_dir / 'pilot_summary.csv'}, history_all.csv, hardware_env.json\n"
            f"Q1 Tables:  {args.output_dir / 'tables/pilot_table.tex'} & pilot_table.md\n"
            f"Q1 Figures: {len(figs)} figures (300 DPI PNG + vector PDF) in {args.output_dir / 'figures'}\n"
            f"{'=' * 116}",
            flush=True,
        )


if __name__ == "__main__":
    main()
