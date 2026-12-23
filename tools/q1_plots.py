#!/usr/bin/env python3
"""Q1 publication-grade figure, LaTeX table, and Markdown report exporter for NeSy-CVT.

Generates 300-DPI PNG and vector PDF figures (headless Agg backend), booktabs LaTeX
tables, and Markdown summaries from pilot or full benchmark JSON/CSV outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _apply_q1_style(plt) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_fig(fig, out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")


def _model_color(model_name: str) -> str:
    if model_name.startswith("nesy_cvt_"):
        return "#0072B2"  # Okabe-Ito Blue for NeSy-CVT family
    return "#D55E00"  # Okabe-Ito Vermilion for baselines


def _short_model(name: str) -> str:
    return (
        name.replace("nesy_cvt_", "NeSy-")
        .replace("resnet101", "ResNet-101")
        .replace("resnet50", "ResNet-50")
        .replace("densenet121", "DenseNet-121")
        .replace("convnext_tiny", "ConvNeXt-T")
        .replace("convnext_small", "ConvNeXt-S")
        .replace("convnext_base", "ConvNeXt-B")
        .replace("swin_t", "Swin-T")
        .replace("swin_s", "Swin-S")
        .replace("swin_b", "Swin-B")
    )


def export_tables(ok_rows: list[dict[str, Any]], tables_dir: Path) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. Markdown summary table
    md_lines = [
        "# NeSy-CVT 2-Epoch Pilot Benchmark & Resource Profile",
        "",
        "| Dataset | Model | Params (M) | Batch | Val Top-1 (%) | Val Macro-F1 (%) | Avg Epoch (s) | Img/s | Peak VRAM (GB) | Reserved VRAM (GB) | Peak RAM (GB) | Est. 1-Seed (h) | Est. 3-Seed (h) |",
        "| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in ok_rows:
        bs_str = f"{r['batch_size']}x{r['grad_accum']}"
        md_lines.append(
            f"| {r['dataset']} | {_short_model(r['model'])} | {r['params_m']:.2f} | {bs_str} | "
            f"{r['val_top1_pct']:.2f} | {r['val_macro_f1_pct']:.2f} | {r['avg_epoch_s']:.2f} | "
            f"{r.get('avg_img_per_s', 0.0):.0f} | {r['peak_vram_gb']:.2f} | "
            f"{r['peak_reserved_gb']:.2f} | {r['peak_ram_gb']:.1f} | "
            f"{r['est_1seed_hours']:.2f} | {r['est_3seed_hours']:.2f} |"
        )
    (tables_dir / "pilot_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 2. Q1 LaTeX booktabs table
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{NeSy-CVT 2-epoch pilot benchmark and GPU/RAM resource profile on RTX 5070 (12\,GB).}",
        r"\label{tab:nesy_cvt_pilot}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrrrr}",
        r"\toprule",
        r"Dataset & Model & Params (M) & Val Top-1 (\%) & Val mF1 (\%) & Epoch (s) & Peak VRAM (GB) & Rsv VRAM (GB) & Peak RAM (GB) & 1-Seed (h) & 3-Seed (h) \\",
        r"\midrule",
    ]
    for r in ok_rows:
        ds_tex = r["dataset"].replace("_", r"\_")
        m_tex = _short_model(r["model"]).replace("_", r"\_")
        tex_lines.append(
            f"{ds_tex} & {m_tex} & {r['params_m']:.2f} & {r['val_top1_pct']:.2f} & "
            f"{r['val_macro_f1_pct']:.2f} & {r['avg_epoch_s']:.2f} & {r['peak_vram_gb']:.2f} & "
            f"{r['peak_reserved_gb']:.2f} & {r['peak_ram_gb']:.1f} & "
            f"{r['est_1seed_hours']:.2f} & {r['est_3seed_hours']:.2f} \\\\"
        )
    tex_lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table*}",
        ]
    )
    (tables_dir / "pilot_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def export_figures(
    ok_rows: list[dict[str, Any]],
    history_rows: list[dict[str, Any]],
    figures_dir: Path,
    vram_limit_gb: float = 12.0,
) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print(
            "  [WARN] matplotlib not installed; skipping Q1 figure generation. "
            "Install with `pip install matplotlib` and re-run `python tools/q1_plots.py`.",
            flush=True,
        )
        return []

    _apply_q1_style(plt)
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    datasets = list(dict.fromkeys(r["dataset"] for r in ok_rows))
    if not datasets:
        return generated

    # Figure 1: Epoch Time & Throughput per Dataset
    n_ds = len(datasets)
    fig, axes = plt.subplots(n_ds, 2, figsize=(13, max(3.2 * n_ds, 4.0)), squeeze=False)
    for row_idx, ds in enumerate(datasets):
        sub = [r for r in ok_rows if r["dataset"] == ds]
        labels = [_short_model(r["model"]) for r in sub]
        colors = [_model_color(r["model"]) for r in sub]
        times = [r["avg_epoch_s"] for r in sub]
        speeds = [r.get("avg_img_per_s", 0.0) for r in sub]

        ax_t, ax_s = axes[row_idx, 0], axes[row_idx, 1]
        y_pos = range(len(labels))
        ax_t.barh(y_pos, times, color=colors, edgecolor="#222222", linewidth=0.5)
        ax_t.set_yticks(list(y_pos))
        ax_t.set_yticklabels(labels)
        ax_t.invert_yaxis()
        ax_t.set_xlabel("Average Epoch Time (s)")
        ax_t.set_title(f"{ds} — Epoch Time (Blue: NeSy-CVT, Orange: Baselines)")

        ax_s.barh(y_pos, speeds, color=colors, edgecolor="#222222", linewidth=0.5)
        ax_s.set_yticks(list(y_pos))
        ax_s.set_yticklabels(labels)
        ax_s.invert_yaxis()
        ax_s.set_xlabel("Throughput (images / sec)")
        ax_s.set_title(f"{ds} — Training Throughput")

    fig.tight_layout()
    _save_fig(fig, figures_dir / "fig1_epoch_time_and_throughput")
    plt.close(fig)
    generated.append("fig1_epoch_time_and_throughput")

    # Figure 2: Peak GPU VRAM (Allocated vs Reserved) against 12 GB Budget
    fig, axes = plt.subplots(n_ds, 1, figsize=(11, max(3.2 * n_ds, 4.0)), squeeze=False)
    for row_idx, ds in enumerate(datasets):
        sub = [r for r in ok_rows if r["dataset"] == ds]
        labels = [_short_model(r["model"]) for r in sub]
        x = list(range(len(labels)))
        width = 0.38
        peak_alloc = [r["peak_vram_gb"] for r in sub]
        peak_rsv = [r["peak_reserved_gb"] for r in sub]

        ax = axes[row_idx, 0]
        ax.bar([i - width / 2 for i in x], peak_alloc, width, label="Peak Allocated (GB)", color="#0072B2")
        ax.bar([i + width / 2 for i in x], peak_rsv, width, label="Peak Reserved (GB)", color="#56B4E9")
        ax.axhline(vram_limit_gb, color="#CC0000", linestyle="--", linewidth=1.2, label=f"GPU Limit ({vram_limit_gb:.0f} GB)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right")
        ax.set_ylabel("GPU VRAM (GB)")
        ax.set_title(f"{ds} — Peak GPU Memory Profile")
        ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    _save_fig(fig, figures_dir / "fig2_vram_profile")
    plt.close(fig)
    generated.append("fig2_vram_profile")

    # Figure 3: Per-Epoch Learning Trajectories (Val Top-1 & Loss)
    if history_rows:
        fig, axes = plt.subplots(n_ds, 2, figsize=(13, max(3.2 * n_ds, 4.0)), squeeze=False)
        for row_idx, ds in enumerate(datasets):
            ds_hist = [h for h in history_rows if h["dataset"] == ds]
            models_in_ds = list(dict.fromkeys(h["model"] for h in ds_hist))
            ax_l, ax_a = axes[row_idx, 0], axes[row_idx, 1]
            for m in models_in_ds:
                mh = sorted([h for h in ds_hist if h["model"] == m], key=lambda item: item["epoch"])
                eps = [h["epoch"] for h in mh]
                losses = [h["train_loss"] for h in mh]
                top1s = [h["val_top1_pct"] for h in mh]
                ls = "-" if m.startswith("nesy_cvt_") else "--"
                marker = "o" if m.startswith("nesy_cvt_") else "s"
                ax_l.plot(eps, losses, linestyle=ls, marker=marker, linewidth=1.6, label=_short_model(m))
                ax_a.plot(eps, top1s, linestyle=ls, marker=marker, linewidth=1.6, label=_short_model(m))
            ax_l.set_xlabel("Epoch")
            ax_l.set_ylabel("Train Loss")
            ax_l.set_title(f"{ds} — Pilot Train Loss")
            ax_a.set_xlabel("Epoch")
            ax_a.set_ylabel("Val Top-1 Accuracy (%)")
            ax_a.set_title(f"{ds} — Pilot Val Top-1")
            ax_a.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=7.5, frameon=True)

        fig.tight_layout()
        _save_fig(fig, figures_dir / "fig3_pilot_learning_curves")
        plt.close(fig)
        generated.append("fig3_pilot_learning_curves")

    # Figure 4: Projected Full-Benchmark Wall-Clock Time (1-Seed & 3-Seed)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ds_1seed = [sum(r["est_1seed_hours"] for r in ok_rows if r["dataset"] == ds) for ds in datasets]
    ds_3seed = [sum(r["est_3seed_hours"] for r in ok_rows if r["dataset"] == ds) for ds in datasets]
    x = list(range(len(datasets)))
    width = 0.36
    ax.bar([i - width / 2 for i in x], ds_1seed, width, label="1 Seed (All Models)", color="#009E73")
    ax.bar([i + width / 2 for i in x], ds_3seed, width, label="3 Seeds (Q1 Mean ± SD)", color="#E69F00")
    for i, (h1, h3) in enumerate(zip(ds_1seed, ds_3seed)):
        ax.text(i - width / 2, h1 + 0.2, f"{h1:.1f}h", ha="center", va="bottom", fontsize=8)
        ax.text(i + width / 2, h3 + 0.2, f"{h3:.1f}h", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=15, ha="right")
    ax.set_ylabel("Projected Wall-Clock Hours")
    ax.set_title("Projected Full-Benchmark Runtime by Dataset (All Models Combined)")
    ax.legend(frameon=True)
    fig.tight_layout()
    _save_fig(fig, figures_dir / "fig4_projected_full_runtime")
    plt.close(fig)
    generated.append("fig4_projected_full_runtime")

    # Figure 5: Pareto Frontier — Params (M) vs Val Top-1 & Peak VRAM
    fig, ax = plt.subplots(figsize=(9, 5))
    for ds_idx, ds in enumerate(datasets):
        sub = [r for r in ok_rows if r["dataset"] == ds]
        for r in sub:
            is_nesy = r["model"].startswith("nesy_cvt_")
            ax.scatter(
                r["params_m"],
                r["val_top1_pct"],
                s=max(40.0, r["peak_vram_gb"] * 35.0),
                marker="o" if is_nesy else "^",
                alpha=0.82,
                color=_model_color(r["model"]),
                edgecolors="#111111",
                linewidths=0.6,
            )
            if ds_idx == 0:
                ax.annotate(
                    _short_model(r["model"]),
                    (r["params_m"], r["val_top1_pct"]),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=7.5,
                )
    ax.set_xlabel("Parameters (Millions)")
    ax.set_ylabel("Pilot Val Top-1 Accuracy (%)")
    ax.set_title("Model Scale vs. Pilot Accuracy (Marker Size = Peak VRAM; Circle = NeSy-CVT, Triangle = Baseline)")
    fig.tight_layout()
    _save_fig(fig, figures_dir / "fig5_params_vs_accuracy_vram")
    plt.close(fig)
    generated.append("fig5_params_vs_accuracy_vram")

    return generated


def export_q1_artifacts(
    *,
    output_dir: Path,
    ok_rows: list[dict[str, Any]],
    history_rows: list[dict[str, Any]],
    vram_limit_gb: float = 12.0,
) -> list[str]:
    export_tables(ok_rows, output_dir / "tables")
    return export_figures(ok_rows, history_rows, output_dir / "figures", vram_limit_gb=vram_limit_gb)


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate Q1 figures and LaTeX tables from pilot JSON.")
    parser.add_argument("--input-dir", type=Path, default=Path("results/pilot-2epoch"))
    parser.add_argument("--vram-limit-gb", type=float, default=12.0)
    args = parser.parse_args()

    summary = json.loads((args.input_dir / "pilot_summary.json").read_text(encoding="utf-8"))
    ok_rows = [r for r in summary if r.get("status") == "ok"]
    hist_path = args.input_dir / "history_all.json"
    history = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else []
    figs = export_q1_artifacts(
        output_dir=args.input_dir,
        ok_rows=ok_rows,
        history_rows=history,
        vram_limit_gb=args.vram_limit_gb,
    )
    print(f"Exported {len(figs)} Q1 figures (PNG 300 DPI + PDF) and LaTeX/MD tables in {args.input_dir}")


if __name__ == "__main__":
    main()
