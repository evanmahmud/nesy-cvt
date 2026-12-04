# CIFAR-100 Run Archives

The complete run folders and checkpoint files are attached to the private GitHub release [`benchmark-archive-2026-12-02`](https://github.com/evanmahmud/nesy-cvt/releases/tag/benchmark-archive-2026-12-02). Download the matching ZIP assets from that release. Verify them with [`run-archives-SHA256SUMS.csv`](run-archives-SHA256SUMS.csv).

The release contains 30 ZIP assets. The 13-model family, five-model comparison, and paper-v2 preflight are each archived as one asset. The 22-model pilot is split into one archive per model, with WideResNet split by fold so every file stays below GitHub's per-release-asset size limit. A separate asset contains the pilot's run-level GPU telemetry.

## Included experiments

| Run | Contents | How to interpret it |
|---|---|---|
| `cifar100-taxonomy-family.zip` | 13 model variants, 3 seeds per variant, checkpoints and run metadata | Exploratory matched comparison. The CIFAR-100 test set had prior exploratory exposure in this project; these results are not an untouched confirmatory holdout. See [`cifar100-taxonomy-family`](cifar100-taxonomy-family/README.md). |
| `cifar100-final-benchmark.zip` | 5-model, 3-seed comparison checkpoints and metadata | Earlier comparison run; use its report and protocol metadata when citing. |
| `cifar100-paper-v2-preflight.zip` | 5 preflight checkpoints and per-run metadata | Pipeline/preflight output, not a final full-length benchmark. |
| `cifar100-5fold-2epoch-*.zip` | 22 models × 5 folds × 3 seeds; 330 fits, 660 completed epochs | Short validation-only timing and pipeline pilot. Two epochs per fit are not enough to support final accuracy or SOTA claims. Do not treat it as a full-training comparison. |

The 22-model pilot reports a single RTX 5070. Its timing summary, epoch-level timing, GPU telemetry, and aggregate JSON/CSV are committed under `results/`. The recorded run reports 660 completed epochs, 330 model-fold-seed fits, and one GPU device. Individual model/fold archives contain the corresponding checkpoints and per-fit logs.

## Files in this repository

- [`results/cifar100-5fold-2epoch-validation.json`](../../results/cifar100-5fold-2epoch-validation.json) and [CSV](../../results/cifar100-5fold-2epoch-validation.csv): aggregate 22-model pilot metrics.
- [`results/epoch_timing.csv`](../../results/epoch_timing.csv) and [`results/timing_summary.csv`](../../results/timing_summary.csv): per-epoch and summarized timing/memory records.
- [`docs/benchmark/cifar100-taxonomy-family/`](cifar100-taxonomy-family/README.md): interactive Plotly charts, PNG figures, source data, and the 13-model comparison table.
- [`docs/paper-artifacts/`](../paper-artifacts/README.md): preserved paper figures and historical reports.
- [`docs/benchmarking.md`](../benchmarking.md): metric definitions, protocol, and limitations.
- [`tools/package_benchmark_archives.py`](../../tools/package_benchmark_archives.py): reproducible ZIP and SHA-256 manifest generator.

All results retain their original run labels and metadata. The short 22-model pilot and earlier exploratory test-set results are clearly marked so they are not confused with confirmatory paper evidence. The repository and release are currently private; only people with repository access can download the archives.
