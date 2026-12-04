# CIFAR-100 comparison artifacts

This folder contains the seed-aggregated 13-model comparison, its source JSON, and high-resolution PNG figures. Interactive Plotly HTML exports are preserved in the [downloadable archive](https://github.com/evanmahmud/nesy-cvt/releases/download/benchmark-archive-2026-12-02/plotly-interactive-html-archive.zip), which keeps the original repository paths.

## Figures

| Figure | Interactive HTML path in archive | Static PNG |
|---|---|---|
| Accuracy, precision, recall, F1, AUC | `docs/benchmark/cifar100-taxonomy-family/quality_metrics.html` | ![Quality metrics](quality_metrics.png) |
| Accuracy vs estimated FLOPs | `docs/benchmark/cifar100-taxonomy-family/flops.html` | ![FLOPs](flops.png) |
| Accuracy vs parameter count | `docs/benchmark/cifar100-taxonomy-family/parameters.html` | ![Parameters](parameters.png) |
| Accuracy vs checkpoint size | `docs/benchmark/cifar100-taxonomy-family/size.html` | ![Checkpoint size](size.png) |
| Accuracy vs batch-1 latency | `docs/benchmark/cifar100-taxonomy-family/latency.html` | ![Latency](latency.png) |
| Accuracy vs batched FPS | `docs/benchmark/cifar100-taxonomy-family/fps.html` | ![Throughput](fps.png) |
| Accuracy vs peak allocated GPU memory | `docs/benchmark/cifar100-taxonomy-family/memory.html` | ![GPU memory](memory.png) |

Open `docs/benchmark/cifar100-taxonomy-family/benchmark_dashboard.html` from the archive in a browser to explore all figures. Hover for values; use the legend to show or hide series. PNG figures remain directly available here and show error bars for sample standard deviation over the three seeds.

## Tables and source data

- [Full comparative table (Markdown)](comparison_table.md)
- [Full comparative table (CSV)](comparison_table.csv)
- [Detailed source report (JSON)](cifar100-taxonomy-detailed.json)
- [Metric definitions, protocol, and caveats](../../benchmarking.md)

The official CIFAR-100 test set had prior exploratory exposure in this project. Treat these metrics as exploratory matched comparisons, not confirmatory results from an untouched test set. FLOPs are analytical estimates; inference speed and memory measurements are specific to the recorded RTX 5070 setup.
