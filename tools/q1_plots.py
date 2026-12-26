#!/usr/bin/env python3
"""Publication-grade figure, LaTeX table, and Markdown report exporter for NeSy-CVT.

Aggregates multi-seed / K-fold runs by (dataset, model) to produce 11 clean
300-DPI PNG + vector PDF figures (plus an interactive 3x2 Plotly HTML dashboard):
    fig1_accuracy_and_f1_leaderboard      - Top-1 & Macro-F1 horizontal bars (Mean +/- SD)
    fig2_epoch_time_and_throughput        - Epoch time & throughput bars (Mean +/- SD)
    fig3_vram_profile                     - Peak allocated & reserved GPU VRAM vs. limit
    fig4_learning_curves_mean_sd          - Train loss & Val Top-1 shaded Mean +/- SD bands
    fig5_params_vs_accuracy               - Log-scale Params (M) vs. Top-1 Pareto frontier
    fig6_fold_stability_boxplot           - Boxplot + fold strip points (Top-1 & Macro-F1)
    fig7_runtime_vs_accuracy_efficiency   - Time vs. Top-1 frontier & Top-1 / VRAM efficiency
    fig8_hardware_telemetry_gpu_ram       - GPU utilization (%) & Peak System RAM (GB)
    fig9_top1_vs_mf1_imbalance_gap        - Top-1 vs. Macro-F1 scatter & class-imbalance gap
    fig10_convergence_heatmap             - Models x Epoch milestone Val Top-1 (%) heatmap
    fig11_scaling_macro_f1_and_lr         - NeSy-CVT scaling Macro-F1 curves & LR schedule
    interactive_dashboard.html            - Interactive Plotly 3x2 dashboard (if installed)
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

# Okabe-Ito colorblind-safe palette
NESY_BLUE = "#0072B2"
NESY_LIGHT = "#56B4E9"
BASE_ORANGE = "#D55E00"
BASE_LIGHT = "#E69F00"
ACCENT_TEAL = "#009E73"
ACCENT_PURPLE = "#CC79A7"
TEXT_DARK = "#1F2937"
GRID_GRAY = "#E5E7EB"


def _apply_pub_style(plt) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": TEXT_DARK,
            "axes.labelsize": 10,
            "axes.labelcolor": TEXT_DARK,
            "axes.edgecolor": "#9CA3AF",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.color": "#374151",
            "ytick.color": "#374151",
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E5E7EB",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID_GRAY,
            "grid.alpha": 0.85,
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_fig(fig, out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")


def _short_model(name: str) -> str:
    mapping = {
        "nesy_cvt_nano": "NeSy-CVT-Nano",
        "nesy_cvt_tiny": "NeSy-CVT-Tiny",
        "nesy_cvt_small": "NeSy-CVT-Small",
        "nesy_cvt_base": "NeSy-CVT-Base",
        "nesy_cvt_large": "NeSy-CVT-Large",
        "nesy_cvt_xl": "NeSy-CVT-XL",
        "densenet121": "DenseNet-121",
        "resnet50": "ResNet-50",
        "resnet101": "ResNet-101",
        "convnext_tiny": "ConvNeXt-Tiny",
        "convnext_small": "ConvNeXt-Small",
        "convnext_base": "ConvNeXt-Base",
        "swin_t": "Swin-T",
        "swin_s": "Swin-S",
        "swin_b": "Swin-B",
    }
    return mapping.get(name, name)


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    m = statistics.mean(values)
    s = statistics.stdev(values) if len(values) > 1 else 0.0
    return m, s


def aggregate_rows(ok_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse per-(seed, fold) rows into one clean Mean ± SD record per (dataset, model)."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in ok_rows:
        grouped.setdefault((r["dataset"], r["model"]), []).append(r)

    agg: list[dict[str, Any]] = []
    for (ds, mdl), grp in grouped.items():
        t1_vals = [float(x.get("best_val_top1_pct", x.get("val_top1_pct", 0.0))) for x in grp]
        f1_vals = [float(x.get("best_val_macro_f1_pct", x.get("val_macro_f1_pct", 0.0))) for x in grp]
        ep_vals = [float(x.get("avg_epoch_s", 0.0)) for x in grp]
        sp_vals = [float(x.get("avg_img_per_s", 0.0)) for x in grp]
        run_min_vals = [float(x.get("total_run_min", 0.0)) for x in grp]
        vram_alloc = [float(x.get("peak_vram_gb", 0.0)) for x in grp]
        vram_rsv = [float(x.get("peak_reserved_gb", 0.0)) for x in grp]
        gpu_avg_vals = [float(x.get("avg_gpu_util_pct", 0.0)) for x in grp]
        gpu_pk_vals = [float(x.get("peak_gpu_util_pct", 0.0)) for x in grp]
        ram_avg_vals = [float(x.get("avg_ram_gb", 0.0)) for x in grp]
        ram_pk_vals = [float(x.get("peak_ram_gb", 0.0)) for x in grp]
        est1_vals = [float(x.get("est_1seed_hours", 0.0)) for x in grp]
        est3_vals = [float(x.get("est_3seed_hours", 0.0)) for x in grp]

        t1_m, t1_s = _mean_std(t1_vals)
        f1_m, f1_s = _mean_std(f1_vals)
        ep_m, ep_s = _mean_std(ep_vals)
        sp_m, sp_s = _mean_std(sp_vals)

        agg.append(
            {
                "dataset": ds,
                "model": mdl,
                "label": _short_model(mdl),
                "is_nesy": mdl.startswith("nesy_cvt_"),
                "n_runs": len(grp),
                "params_m": float(grp[0]["params_m"]),
                "batch_size": grp[0].get("batch_size", ""),
                "grad_accum": grp[0].get("grad_accum", ""),
                "top1_mean": round(t1_m, 2),
                "top1_std": round(t1_s, 2),
                "mf1_mean": round(f1_m, 2),
                "mf1_std": round(f1_s, 2),
                "gap_mean": round(t1_m - f1_m, 2),
                "epoch_s_mean": round(ep_m, 2),
                "epoch_s_std": round(ep_s, 2),
                "img_s_mean": round(sp_m, 1),
                "img_s_std": round(sp_s, 1),
                "run_min_mean": round(statistics.mean(run_min_vals), 2),
                "total_time_min": round(sum(run_min_vals), 2),
                "avg_gpu_util_pct": round(statistics.mean(gpu_avg_vals), 1),
                "peak_gpu_util_pct": round(max(gpu_pk_vals), 1),
                "peak_vram_gb": round(max(vram_alloc), 2),
                "peak_reserved_gb": round(max(vram_rsv), 2),
                "avg_ram_gb": round(statistics.mean(ram_avg_vals), 2),
                "peak_ram_gb": round(max(ram_pk_vals), 1),
                "est_1run_hours": round(statistics.mean(est1_vals), 2),
                "est_3run_hours": round(statistics.mean(est3_vals), 2),
            }
        )
    return agg


def export_tables(ok_rows: list[dict[str, Any]], tables_dir: Path) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    agg_rows = aggregate_rows(ok_rows)
    agg_rows.sort(key=lambda r: (r["dataset"], -r["top1_mean"]))

    md_lines = [
        "# NeSy-CVT Aggregated Benchmark Leaderboard (Mean ± SD)",
        "",
        "| Dataset | Model | n | Params (M) | Best Top-1 (%) | Best Macro-F1 (%) | Gap (T1−mF1) | Epoch (s) | Img/s | Peak VRAM (GB) | Peak RAM (GB) | GPU Util (%) |",
        "| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in agg_rows:
        t1 = f"{r['top1_mean']:.2f} ± {r['top1_std']:.2f}" if r["n_runs"] > 1 else f"{r['top1_mean']:.2f}"
        f1 = f"{r['mf1_mean']:.2f} ± {r['mf1_std']:.2f}" if r["n_runs"] > 1 else f"{r['mf1_mean']:.2f}"
        md_lines.append(
            f"| {r['dataset']} | {r['label']} | {r['n_runs']} | {r['params_m']:.2f} | "
            f"{t1} | {f1} | {r['gap_mean']:.2f} | {r['epoch_s_mean']:.2f} | {r['img_s_mean']:.0f} | "
            f"{r['peak_vram_gb']:.2f} | {r['peak_ram_gb']:.1f} | {r['avg_gpu_util_pct']:.0f} |"
        )
    (tables_dir / "pilot_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Controlled benchmark summary (Mean $\pm$ SD across repeated runs) on RTX 5070 (12\,GB).}",
        r"\label{tab:nesy_cvt_benchmark}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrrrr}",
        r"\toprule",
        r"Dataset & Model & $n$ & Params (M) & Top-1 (\%) & Macro-F1 (\%) & Gap & Epoch (s) & VRAM (GB) & RAM (GB) & GPU (\%) \\",
        r"\midrule",
    ]
    for r in agg_rows:
        ds_tex = r["dataset"].replace("_", r"\_")
        m_tex = r["label"].replace("_", r"\_")
        if r["is_nesy"]:
            m_tex = rf"\textbf{{{m_tex}}}"
        t1 = rf"{r['top1_mean']:.2f} $\pm$ {r['top1_std']:.2f}" if r["n_runs"] > 1 else f"{r['top1_mean']:.2f}"
        f1 = rf"{r['mf1_mean']:.2f} $\pm$ {r['mf1_std']:.2f}" if r["n_runs"] > 1 else f"{r['mf1_mean']:.2f}"
        tex_lines.append(
            f"{ds_tex} & {m_tex} & {r['n_runs']} & {r['params_m']:.2f} & {t1} & {f1} & "
            f"{r['gap_mean']:.2f} & {r['epoch_s_mean']:.2f} & {r['peak_vram_gb']:.2f} & "
            f"{r['peak_ram_gb']:.1f} & {r['avg_gpu_util_pct']:.0f} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (tables_dir / "pilot_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def _export_plotly_dashboard(
    ok_rows: list[dict[str, Any]],
    agg_rows: list[dict[str, Any]],
    figures_dir: Path,
) -> bool:
    """Export an interactive 3x2 Plotly HTML dashboard if plotly is installed."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ModuleNotFoundError:
        return False

    datasets = list(dict.fromkeys(r["dataset"] for r in agg_rows))
    if not datasets:
        return False
    ds = datasets[0]
    sub = sorted([r for r in agg_rows if r["dataset"] == ds], key=lambda x: -x["top1_mean"])
    raw_ds = [r for r in ok_rows if r["dataset"] == ds]

    fig = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=(
            f"{ds} — Best Val Top-1 (% ± SD)",
            f"{ds} — Best Macro-F1 (% ± SD)",
            "Parameter Efficiency (Params M vs. Top-1 %)",
            "Top-1 vs. Macro-F1 (Class-Imbalance Resilience)",
            "Fold Stability — Val Top-1 Distribution",
            "Peak GPU VRAM (GB)",
        ),
        vertical_spacing=0.11,
        horizontal_spacing=0.09,
    )

    labels = [r["label"] for r in sub]
    colors = [NESY_BLUE if r["is_nesy"] else BASE_ORANGE for r in sub]

    fig.add_trace(
        go.Bar(
            x=labels,
            y=[r["top1_mean"] for r in sub],
            error_y=dict(type="data", array=[r["top1_std"] for r in sub]),
            marker_color=colors,
            hovertemplate="%{x}<br>Top-1: %{y:.2f}%<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=[r["mf1_mean"] for r in sub],
            error_y=dict(type="data", array=[r["mf1_std"] for r in sub]),
            marker_color=colors,
            hovertemplate="%{x}<br>Macro-F1: %{y:.2f}%<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    for is_nesy, group_name, color, sym in (
        (True, "NeSy-CVT", NESY_BLUE, "circle"),
        (False, "Baselines", BASE_ORANGE, "triangle-up"),
    ):
        g = [r for r in sub if r["is_nesy"] == is_nesy]
        fig.add_trace(
            go.Scatter(
                x=[r["params_m"] for r in g],
                y=[r["top1_mean"] for r in g],
                error_y=dict(type="data", array=[r["top1_std"] for r in g]),
                mode="markers+text",
                text=[r["label"].replace("NeSy-CVT-", "N-") for r in g],
                textposition="top center",
                marker=dict(size=12, color=color, symbol=sym, line=dict(width=1, color="white")),
                name=group_name,
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[r["mf1_mean"] for r in g],
                y=[r["top1_mean"] for r in g],
                mode="markers+text",
                text=[r["label"].replace("NeSy-CVT-", "N-") for r in g],
                textposition="top center",
                marker=dict(size=12, color=color, symbol=sym, line=dict(width=1, color="white")),
                showlegend=False,
            ),
            row=2,
            col=2,
        )
    for r in sub:
        vals = [
            float(x.get("best_val_top1_pct", x.get("val_top1_pct", 0.0)))
            for x in raw_ds
            if x["model"] == r["model"]
        ]
        fig.add_trace(
            go.Box(
                y=vals,
                name=r["label"],
                marker_color=NESY_BLUE if r["is_nesy"] else BASE_ORANGE,
                boxpoints="all",
                jitter=0.35,
                pointpos=-1.6,
                showlegend=False,
            ),
            row=3,
            col=1,
        )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=[r["peak_vram_gb"] for r in sub],
            marker_color=colors,
            hovertemplate="%{x}<br>Peak VRAM: %{y:.2f} GB<extra></extra>",
            showlegend=False,
        ),
        row=3,
        col=2,
    )
    fig.update_layout(
        title_text=f"NeSy-CVT Interactive Benchmark Dashboard — {ds}",
        template="plotly_white",
        height=1180,
        font=dict(family="Inter, DejaVu Sans, sans-serif", size=11.5),
    )
    fig.update_xaxes(type="log", title_text="Params (M)", row=2, col=1)
    fig.update_xaxes(title_text="Macro-F1 (%)", row=2, col=2)
    fig.update_yaxes(title_text="Top-1 (%)", row=2, col=2)
    for r_i, c_i in ((1, 1), (1, 2), (3, 1), (3, 2)):
        fig.update_xaxes(tickangle=-35, row=r_i, col=c_i)
    fig.write_html(figures_dir / "interactive_dashboard.html", include_plotlyjs="cdn")
    return True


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
        import numpy as np
        from matplotlib.patches import Patch
    except ModuleNotFoundError:
        print(
            "  [WARN] matplotlib/numpy not installed; skipping figure generation. "
            "Install with `pip install matplotlib numpy` and re-run `python tools/q1_plots.py`.",
            flush=True,
        )
        return []

    _apply_pub_style(plt)
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    agg_rows = aggregate_rows(ok_rows)
    datasets = list(dict.fromkeys(r["dataset"] for r in agg_rows))
    if not datasets:
        return generated

    n_ds = len(datasets)
    legend_handles = [
        Patch(facecolor=NESY_BLUE, edgecolor="none", label="NeSy-CVT (Ours)"),
        Patch(facecolor=BASE_ORANGE, edgecolor="none", label="Baselines"),
    ]

    # Figure 1: Main Leaderboard — Best Val Top-1 & Macro-F1 (Mean ± SD)
    fig, axes = plt.subplots(n_ds, 2, figsize=(14.5, max(5.8 * n_ds, 5.8)), squeeze=False)
    for row_idx, ds in enumerate(datasets):
        sub_t1 = sorted([r for r in agg_rows if r["dataset"] == ds], key=lambda x: -x["top1_mean"])
        sub_f1 = sorted([r for r in agg_rows if r["dataset"] == ds], key=lambda x: -x["mf1_mean"])

        for ax, sub, key_m, key_s, xlabel, title_suffix in (
            (axes[row_idx, 0], sub_t1, "top1_mean", "top1_std", "Best Validation Top-1 Accuracy (%)", "Top-1 Accuracy (Mean ± SD)"),
            (axes[row_idx, 1], sub_f1, "mf1_mean", "mf1_std", "Best Validation Macro-F1 (%)", "Macro-F1 (Mean ± SD)"),
        ):
            y_pos = list(range(len(sub)))
            vals = [r[key_m] for r in sub]
            errs = [r[key_s] for r in sub]
            colors = [NESY_BLUE if r["is_nesy"] else BASE_ORANGE for r in sub]
            ax.barh(y_pos, vals, xerr=errs, color=colors, alpha=0.92, height=0.68,
                    error_kw=dict(ecolor="#374151", lw=1.1, capsize=2.5))
            ax.set_yticks(y_pos)
            ax.set_yticklabels([r["label"] for r in sub])
            ax.invert_yaxis()
            ax.set_xlabel(xlabel)
            ax.set_title(f"{ds} — {title_suffix}", pad=10)
            ax.grid(axis="y", visible=False)
            lo = max(0.0, min(v - e for v, e in zip(vals, errs)) - 4.0)
            hi = min(100.0, max(v + e for v, e in zip(vals, errs)) + 7.5)
            ax.set_xlim(lo, hi)
            for i, (v, e) in enumerate(zip(vals, errs)):
                txt = f"{v:.2f}±{e:.2f}" if sub[i]["n_runs"] > 1 else f"{v:.2f}"
                ax.text(v + e + (hi - lo) * 0.012, i, txt, va="center", fontsize=8.0, color=TEXT_DARK)
        axes[row_idx, 1].legend(handles=legend_handles, loc="lower right")
    fig.tight_layout(w_pad=3.0)
    _save_fig(fig, figures_dir / "fig1_accuracy_and_f1_leaderboard")
    plt.close(fig)
    generated.append("fig1_accuracy_and_f1_leaderboard")

    # Figure 2: Epoch Time & Throughput (Mean ± SD)
    fig, axes = plt.subplots(n_ds, 2, figsize=(14.0, max(5.6 * n_ds, 5.6)), squeeze=False)
    for row_idx, ds in enumerate(datasets):
        sub_t = sorted([r for r in agg_rows if r["dataset"] == ds], key=lambda x: x["epoch_s_mean"])
        sub_s = sorted([r for r in agg_rows if r["dataset"] == ds], key=lambda x: -x["img_s_mean"])

        for ax, sub, key_m, key_s, xlabel, title_suffix in (
            (axes[row_idx, 0], sub_t, "epoch_s_mean", "epoch_s_std", "Average Epoch Time (s)", "Epoch Time (Mean ± SD)"),
            (axes[row_idx, 1], sub_s, "img_s_mean", "img_s_std", "Throughput (images / sec)", "Training Throughput (Mean ± SD)"),
        ):
            y_pos = list(range(len(sub)))
            vals = [r[key_m] for r in sub]
            errs = [r[key_s] for r in sub]
            colors = [NESY_BLUE if r["is_nesy"] else BASE_ORANGE for r in sub]
            ax.barh(y_pos, vals, xerr=errs, color=colors, alpha=0.92, height=0.68,
                    error_kw=dict(ecolor="#374151", lw=1.0, capsize=2.2))
            ax.set_yticks(y_pos)
            ax.set_yticklabels([r["label"] for r in sub])
            ax.invert_yaxis()
            ax.set_xlabel(xlabel)
            ax.set_title(f"{ds} — {title_suffix}", pad=10)
            ax.grid(axis="y", visible=False)
            hi = max(v + e for v, e in zip(vals, errs)) * 1.18
            ax.set_xlim(0, hi)
            for i, (v, e) in enumerate(zip(vals, errs)):
                fmt = f"{v:.1f}s" if "Time" in title_suffix else f"{v:.0f}/s"
                ax.text(v + e + hi * 0.012, i, fmt, va="center", fontsize=8.0, color=TEXT_DARK)
        axes[row_idx, 0].legend(handles=legend_handles, loc="lower right")
    fig.tight_layout(w_pad=3.0)
    _save_fig(fig, figures_dir / "fig2_epoch_time_and_throughput")
    plt.close(fig)
    generated.append("fig2_epoch_time_and_throughput")

    # Figure 3: Peak GPU VRAM Profile
    fig, axes = plt.subplots(n_ds, 1, figsize=(13.0, max(4.8 * n_ds, 4.8)), squeeze=False)
    for row_idx, ds in enumerate(datasets):
        sub = sorted([r for r in agg_rows if r["dataset"] == ds], key=lambda x: x["params_m"])
        x = list(range(len(sub)))
        width = 0.38
        ax = axes[row_idx, 0]
        ax.bar([i - width / 2 for i in x], [r["peak_vram_gb"] for r in sub], width,
               label="Peak Allocated VRAM (GB)", color=NESY_BLUE, alpha=0.92)
        ax.bar([i + width / 2 for i in x], [r["peak_reserved_gb"] for r in sub], width,
               label="Peak Reserved VRAM (GB)", color=NESY_LIGHT, alpha=0.92)
        ax.axhline(vram_limit_gb, color="#DC2626", linestyle="--", linewidth=1.3,
                   label=f"GPU VRAM Limit ({vram_limit_gb:.1f} GB)")
        ax.set_xticks(x)
        ax.set_xticklabels([r["label"] for r in sub], rotation=30, ha="right")
        ax.set_ylabel("GPU VRAM (GB)")
        ax.set_ylim(0, max(vram_limit_gb * 1.12, max(r["peak_reserved_gb"] for r in sub) * 1.15))
        ax.set_title(f"{ds} — Peak GPU Memory Profile (Sorted by Model Size)", pad=10)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper left", ncol=3)
        for i, r in enumerate(sub):
            ax.text(i - width / 2, r["peak_vram_gb"] + 0.18, f"{r['peak_vram_gb']:.1f}",
                    ha="center", va="bottom", fontsize=7.0, color=TEXT_DARK)
    fig.tight_layout()
    _save_fig(fig, figures_dir / "fig3_vram_profile")
    plt.close(fig)
    generated.append("fig3_vram_profile")

    # Figure 4: Smooth Mean ± 1 SD Learning Curves (Top 4 NeSy-CVT vs Top 4 Baselines)
    if history_rows:
        fig, axes = plt.subplots(n_ds, 2, figsize=(14.5, max(5.2 * n_ds, 5.2)), squeeze=False)
        nesy_cmap = ["#08306B", "#0072B2", "#2B8CBE", "#56B4E9"]
        base_cmap = ["#7F2704", "#D55E00", "#E69F00", "#CC79A7"]
        for row_idx, ds in enumerate(datasets):
            ds_agg = sorted([r for r in agg_rows if r["dataset"] == ds], key=lambda x: -x["top1_mean"])
            top_nesy = [r["model"] for r in ds_agg if r["is_nesy"]][:4]
            top_base = [r["model"] for r in ds_agg if not r["is_nesy"]][:4]
            selected = [(m, True, nesy_cmap[i % len(nesy_cmap)]) for i, m in enumerate(top_nesy)] + [
                (m, False, base_cmap[i % len(base_cmap)]) for i, m in enumerate(top_base)
            ]
            ax_l, ax_a = axes[row_idx, 0], axes[row_idx, 1]
            for mdl, is_nesy, color in selected:
                by_ep: dict[int, tuple[list[float], list[float]]] = {}
                for h in history_rows:
                    if h["dataset"] == ds and h["model"] == mdl:
                        ep = int(h["epoch"])
                        bucket = by_ep.setdefault(ep, ([], []))
                        bucket[0].append(float(h["train_loss"]))
                        bucket[1].append(float(h["val_top1_pct"]))
                if not by_ep:
                    continue
                eps = sorted(by_ep)
                l_mean = [statistics.mean(by_ep[e][0]) for e in eps]
                l_std = [statistics.stdev(by_ep[e][0]) if len(by_ep[e][0]) > 1 else 0.0 for e in eps]
                a_mean = [statistics.mean(by_ep[e][1]) for e in eps]
                a_std = [statistics.stdev(by_ep[e][1]) if len(by_ep[e][1]) > 1 else 0.0 for e in eps]
                ls = "-" if is_nesy else "--"
                lw = 2.0 if is_nesy else 1.7
                ax_l.plot(eps, l_mean, color=color, linestyle=ls, linewidth=lw, label=_short_model(mdl))
                ax_l.fill_between(eps, [m - s for m, s in zip(l_mean, l_std)], [m + s for m, s in zip(l_mean, l_std)], color=color, alpha=0.10)
                ax_a.plot(eps, a_mean, color=color, linestyle=ls, linewidth=lw, label=_short_model(mdl))
                ax_a.fill_between(eps, [m - s for m, s in zip(a_mean, a_std)], [m + s for m, s in zip(a_mean, a_std)], color=color, alpha=0.10)
            ax_l.set_xlabel("Epoch")
            ax_l.set_ylabel("Train Loss (Mean ± SD)")
            ax_l.set_title(f"{ds} — Training Loss Convergence (Top 4 vs Top 4)", pad=10)
            ax_a.set_xlabel("Epoch")
            ax_a.set_ylabel("Validation Top-1 Accuracy (%)")
            ax_a.set_title(f"{ds} — Validation Accuracy (Mean ± SD)", pad=10)
            ax_a.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", title="Solid: NeSy-CVT | Dashed: Baseline")
        fig.tight_layout()
        _save_fig(fig, figures_dir / "fig4_learning_curves_mean_sd")
        plt.close(fig)
        generated.append("fig4_learning_curves_mean_sd")

    # Figure 5: Log-Scale Params (M) vs Top-1 (%) Pareto Frontier
    label_offsets = {
        "nesy_cvt_nano": (0, -17),
        "densenet121": (0, 12),
        "nesy_cvt_tiny": (0, 12),
        "nesy_cvt_small": (0, 13),
        "resnet50": (-24, -15),
        "convnext_tiny": (14, -13),
        "swin_t": (14, -6),
        "resnet101": (-30, 8),
        "nesy_cvt_base": (0, 13),
        "swin_s": (14, 8),
        "convnext_small": (14, -14),
        "swin_b": (-26, 10),
        "convnext_base": (12, -14),
        "nesy_cvt_large": (0, 14),
        "nesy_cvt_xl": (-10, -17),
    }
    for ds in datasets:
        sub = [r for r in agg_rows if r["dataset"] == ds]
        fig, ax = plt.subplots(figsize=(10.8, 6.2))
        nesy_pts = sorted([r for r in sub if r["is_nesy"]], key=lambda x: x["params_m"])
        if len(nesy_pts) >= 2:
            ax.plot([r["params_m"] for r in nesy_pts], [r["top1_mean"] for r in nesy_pts],
                    color=NESY_BLUE, linewidth=1.6, alpha=0.6, zorder=2)
        for r in sub:
            color = NESY_BLUE if r["is_nesy"] else BASE_ORANGE
            marker = "o" if r["is_nesy"] else "^"
            ax.errorbar(r["params_m"], r["top1_mean"], yerr=r["top1_std"],
                        fmt="none", ecolor=color, alpha=0.55, elinewidth=1.2, capsize=3, zorder=3)
            ax.scatter(r["params_m"], r["top1_mean"], s=max(95.0, r["peak_vram_gb"] * 40.0),
                       marker=marker, color=color, edgecolors="white", linewidths=1.0, alpha=0.95, zorder=4)
            dx, dy = label_offsets.get(r["model"], (8, 8))
            ax.annotate(f"{r['label']}\n{r['top1_mean']:.2f}%", (r["params_m"], r["top1_mean"]),
                        textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=7.3,
                        color=TEXT_DARK, bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.78))
        ax.set_xscale("log")
        ax.set_xticks([7, 15, 25, 45, 90, 150])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Parameters (Millions, log scale)")
        ax.set_ylabel("Best Validation Top-1 Accuracy (%, Mean ± SD)")
        ax.set_title(f"{ds} — Accuracy vs. Parameter Budget (Marker Size = Peak VRAM)", pad=12)
        ax.legend(handles=legend_handles, loc="lower right")
        fig.tight_layout()
        fname = f"fig5_params_vs_accuracy_{ds}" if len(datasets) > 1 else "fig5_params_vs_accuracy"
        _save_fig(fig, figures_dir / fname)
        plt.close(fig)
        generated.append(fname)

    # Figure 6: Cross-Fold Stability Boxplots + Individual Fold Points
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(n_ds, 2, figsize=(15.0, max(6.2 * n_ds, 6.2)), squeeze=False)
    for row_idx, ds in enumerate(datasets):
        sub_t1 = sorted([r for r in agg_rows if r["dataset"] == ds], key=lambda x: -x["top1_mean"])
        sub_f1 = sorted([r for r in agg_rows if r["dataset"] == ds], key=lambda x: -x["mf1_mean"])
        raw_ds = [r for r in ok_rows if r["dataset"] == ds]

        for ax, sub, metric_key, fallback_key, xlabel, title_suffix in (
            (axes[row_idx, 0], sub_t1, "best_val_top1_pct", "val_top1_pct", "Best Val Top-1 (%)", "Top-1 Fold Distribution"),
            (axes[row_idx, 1], sub_f1, "best_val_macro_f1_pct", "val_macro_f1_pct", "Best Val Macro-F1 (%)", "Macro-F1 Fold Distribution"),
        ):
            data = [
                [float(x.get(metric_key, x.get(fallback_key, 0.0))) for x in raw_ds if x["model"] == r["model"]]
                for r in sub
            ]
            bp = ax.boxplot(
                data,
                vert=False,
                patch_artist=True,
                widths=0.58,
                showfliers=False,
                medianprops=dict(color="#111827", linewidth=1.6),
                whiskerprops=dict(color="#4B5563", linewidth=1.0),
                capprops=dict(color="#4B5563", linewidth=1.0),
            )
            for idx, (patch, r) in enumerate(zip(bp["boxes"], sub)):
                c = NESY_BLUE if r["is_nesy"] else BASE_ORANGE
                patch.set_facecolor(c)
                patch.set_alpha(0.32)
                patch.set_edgecolor(c)
                patch.set_linewidth(1.1)
                pts = data[idx]
                jitter = rng.uniform(-0.16, 0.16, size=len(pts))
                ax.scatter(pts, np.full(len(pts), idx + 1) + jitter, color=c, s=18, alpha=0.85, zorder=3)
            ax.set_yticks(range(1, len(sub) + 1))
            ax.set_yticklabels([r["label"] for r in sub])
            ax.invert_yaxis()
            ax.set_xlabel(xlabel)
            ax.set_title(f"{ds} — {title_suffix}", pad=10)
            ax.grid(axis="y", visible=False)
        axes[row_idx, 1].legend(handles=legend_handles, loc="lower right")
    fig.tight_layout(w_pad=3.0)
    _save_fig(fig, figures_dir / "fig6_fold_stability_boxplot")
    plt.close(fig)
    generated.append("fig6_fold_stability_boxplot")

    # Figure 7: Runtime vs. Accuracy Frontier & Accuracy-per-GB-VRAM
    fig, axes = plt.subplots(n_ds, 2, figsize=(14.5, max(5.6 * n_ds, 5.6)), squeeze=False)
    for row_idx, ds in enumerate(datasets):
        sub = [r for r in agg_rows if r["dataset"] == ds]
        ax_l, ax_r = axes[row_idx, 0], axes[row_idx, 1]
        for r in sub:
            c = NESY_BLUE if r["is_nesy"] else BASE_ORANGE
            m = "o" if r["is_nesy"] else "^"
            ax_l.scatter(r["run_min_mean"], r["top1_mean"], s=max(85.0, r["params_m"] * 2.4),
                         color=c, marker=m, edgecolors="white", linewidths=0.9, alpha=0.92, zorder=4)
            ax_l.annotate(r["label"].replace("NeSy-CVT-", "N-"), (r["run_min_mean"], r["top1_mean"]),
                          textcoords="offset points", xytext=(0, 9), ha="center", fontsize=7.0, color=TEXT_DARK)
        ax_l.set_xlabel("Average Time per Fold (minutes)")
        ax_l.set_ylabel("Best Val Top-1 (%)")
        ax_l.set_title(f"{ds} — Compute Time vs. Accuracy (Size = Params)", pad=10)
        ax_l.legend(handles=legend_handles, loc="lower right")

        sub_eff = sorted(sub, key=lambda x: -(x["top1_mean"] / max(x["peak_vram_gb"], 0.1)))
        eff_vals = [r["top1_mean"] / max(r["peak_vram_gb"], 0.1) for r in sub_eff]
        y_pos = list(range(len(sub_eff)))
        ax_r.barh(y_pos, eff_vals, color=[NESY_BLUE if r["is_nesy"] else BASE_ORANGE for r in sub_eff], alpha=0.92, height=0.68)
        ax_r.set_yticks(y_pos)
        ax_r.set_yticklabels([r["label"] for r in sub_eff])
        ax_r.invert_yaxis()
        ax_r.set_xlabel("Top-1 Accuracy per Peak VRAM GB (% / GB)")
        ax_r.set_title(f"{ds} — Memory Efficiency Score", pad=10)
        ax_r.grid(axis="y", visible=False)
        for i, v in enumerate(eff_vals):
            ax_r.text(v + 0.35, i, f"{v:.1f}", va="center", fontsize=7.8, color=TEXT_DARK)
    fig.tight_layout(w_pad=3.0)
    _save_fig(fig, figures_dir / "fig7_runtime_vs_accuracy_efficiency")
    plt.close(fig)
    generated.append("fig7_runtime_vs_accuracy_efficiency")

    # Figure 8: Hardware Telemetry — GPU Utilization (%) & Peak System RAM (GB)
    fig, axes = plt.subplots(n_ds, 2, figsize=(14.5, max(5.2 * n_ds, 5.2)), squeeze=False)
    for row_idx, ds in enumerate(datasets):
        sub = sorted([r for r in agg_rows if r["dataset"] == ds], key=lambda x: x["params_m"])
        x = np.arange(len(sub))
        w = 0.38
        ax_g, ax_m = axes[row_idx, 0], axes[row_idx, 1]
        ax_g.bar(x - w / 2, [r["avg_gpu_util_pct"] for r in sub], w, label="Avg GPU Util (%)", color=ACCENT_TEAL, alpha=0.92)
        ax_g.bar(x + w / 2, [r["peak_gpu_util_pct"] for r in sub], w, label="Peak GPU Util (%)", color=NESY_LIGHT, alpha=0.92)
        ax_g.set_xticks(x)
        ax_g.set_xticklabels([r["label"] for r in sub], rotation=35, ha="right", fontsize=8)
        ax_g.set_ylabel("GPU Utilization (%)")
        ax_g.set_ylim(0, 112)
        ax_g.set_title(f"{ds} — GPU Compute Utilization", pad=10)
        ax_g.grid(axis="x", visible=False)
        ax_g.legend(loc="lower right")

        ax_m.bar(x - w / 2, [r["avg_ram_gb"] for r in sub], w, label="Avg RAM (GB)", color=BASE_LIGHT, alpha=0.92)
        ax_m.bar(x + w / 2, [r["peak_ram_gb"] for r in sub], w, label="Peak RAM (GB)", color=BASE_ORANGE, alpha=0.92)
        ax_m.set_xticks(x)
        ax_m.set_xticklabels([r["label"] for r in sub], rotation=35, ha="right", fontsize=8)
        ax_m.set_ylabel("Host System RAM (GB)")
        ax_m.set_ylim(0, max(r["peak_ram_gb"] for r in sub) * 1.25)
        ax_m.set_title(f"{ds} — System RAM Consumption", pad=10)
        ax_m.grid(axis="x", visible=False)
        ax_m.legend(loc="upper left")
    fig.tight_layout(w_pad=3.0)
    _save_fig(fig, figures_dir / "fig8_hardware_telemetry_gpu_ram")
    plt.close(fig)
    generated.append("fig8_hardware_telemetry_gpu_ram")

    # Figure 9: Top-1 vs. Macro-F1 Scatter & Class-Imbalance Gap
    fig, axes = plt.subplots(n_ds, 2, figsize=(14.5, max(5.6 * n_ds, 5.6)), squeeze=False)
    for row_idx, ds in enumerate(datasets):
        sub = [r for r in agg_rows if r["dataset"] == ds]
        ax_s, ax_g = axes[row_idx, 0], axes[row_idx, 1]
        for r in sub:
            c = NESY_BLUE if r["is_nesy"] else BASE_ORANGE
            m = "o" if r["is_nesy"] else "^"
            ax_s.scatter(r["mf1_mean"], r["top1_mean"], s=max(90.0, r["params_m"] * 2.2),
                         color=c, marker=m, edgecolors="white", linewidths=0.9, alpha=0.92, zorder=4)
            ax_s.annotate(r["label"].replace("NeSy-CVT-", "N-"), (r["mf1_mean"], r["top1_mean"]),
                          textcoords="offset points", xytext=(0, 8), ha="center", fontsize=6.9, color=TEXT_DARK)
        ax_s.set_xlabel("Best Val Macro-F1 (%)")
        ax_s.set_ylabel("Best Val Top-1 (%)")
        ax_s.set_title(f"{ds} — Top-1 vs. Macro-F1 (Top-Right = Best Balance)", pad=10)
        ax_s.legend(handles=legend_handles, loc="lower right")

        sub_gap = sorted(sub, key=lambda x: x["gap_mean"])
        y_pos = list(range(len(sub_gap)))
        gaps = [r["gap_mean"] for r in sub_gap]
        ax_g.barh(y_pos, gaps, color=[NESY_BLUE if r["is_nesy"] else BASE_ORANGE for r in sub_gap], alpha=0.92, height=0.68)
        ax_g.set_yticks(y_pos)
        ax_g.set_yticklabels([r["label"] for r in sub_gap])
        ax_g.invert_yaxis()
        ax_g.set_xlabel("Top-1 minus Macro-F1 (pp, Lower = More Balanced)")
        ax_g.set_title(f"{ds} — Class-Imbalance Sensitivity Gap", pad=10)
        ax_g.grid(axis="y", visible=False)
        for i, v in enumerate(gaps):
            ax_g.text(v + 0.4, i, f"{v:.1f}", va="center", fontsize=7.8, color=TEXT_DARK)
    fig.tight_layout(w_pad=3.0)
    _save_fig(fig, figures_dir / "fig9_top1_vs_mf1_imbalance_gap")
    plt.close(fig)
    generated.append("fig9_top1_vs_mf1_imbalance_gap")

    # Figure 10: Convergence Milestone Heatmap (Models x Epoch)
    if history_rows:
        for ds in datasets:
            ds_agg = sorted([r for r in agg_rows if r["dataset"] == ds], key=lambda x: -x["top1_mean"])
            all_eps = sorted({int(h["epoch"]) for h in history_rows if h["dataset"] == ds})
            if not all_eps:
                continue
            max_ep = max(all_eps)
            candidates = [1, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100]
            milestones = [e for e in candidates if e in all_eps and e <= max_ep]
            if max_ep not in milestones:
                milestones.append(max_ep)
            if len(milestones) > 8:
                idxs = np.linspace(0, len(milestones) - 1, 8, dtype=int)
                milestones = sorted({milestones[i] for i in idxs})

            matrix = np.zeros((len(ds_agg), len(milestones)))
            for i, r in enumerate(ds_agg):
                for j, ep in enumerate(milestones):
                    vals = [
                        float(h["val_top1_pct"])
                        for h in history_rows
                        if h["dataset"] == ds and h["model"] == r["model"] and int(h["epoch"]) == ep
                    ]
                    matrix[i, j] = statistics.mean(vals) if vals else np.nan

            fig, ax = plt.subplots(figsize=(max(9.5, len(milestones) * 1.25), max(5.8, len(ds_agg) * 0.42)))
            im = ax.imshow(matrix, aspect="auto", cmap="YlGnBu")
            ax.set_xticks(range(len(milestones)))
            ax.set_xticklabels([f"Ep {e}" for e in milestones])
            ax.set_yticks(range(len(ds_agg)))
            ax.set_yticklabels([r["label"] for r in ds_agg])
            ax.grid(False)
            vmin = np.nanmin(matrix)
            vmax = np.nanmax(matrix)
            mid = vmin + 0.55 * (vmax - vmin)
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    val = matrix[i, j]
                    if not np.isnan(val):
                        ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8.0,
                                color="white" if val > mid else TEXT_DARK)
            cbar = fig.colorbar(im, ax=ax, pad=0.02)
            cbar.set_label("Mean Val Top-1 (%)")
            ax.set_title(f"{ds} — Validation Accuracy Across Training Milestones", pad=12)
            fig.tight_layout()
            fname = f"fig10_convergence_heatmap_{ds}" if len(datasets) > 1 else "fig10_convergence_heatmap"
            _save_fig(fig, figures_dir / fname)
            plt.close(fig)
            generated.append(fname)

        # Figure 11: NeSy-CVT Scaling Family Macro-F1 Curves vs Best Baseline & LR Schedule
        fig, axes = plt.subplots(n_ds, 2, figsize=(14.5, max(5.2 * n_ds, 5.2)), squeeze=False)
        scale_colors = ["#9ECAE1", "#6BAED6", "#4292C6", "#2171B5", "#08519C", "#08306B"]
        scale_order = ["nesy_cvt_nano", "nesy_cvt_tiny", "nesy_cvt_small", "nesy_cvt_base", "nesy_cvt_large", "nesy_cvt_xl"]
        for row_idx, ds in enumerate(datasets):
            ds_agg = sorted([r for r in agg_rows if r["dataset"] == ds], key=lambda x: -x["mf1_mean"])
            best_base = next((r["model"] for r in ds_agg if not r["is_nesy"]), None)
            ax_f, ax_lr = axes[row_idx, 0], axes[row_idx, 1]
            for idx, mdl in enumerate(scale_order):
                by_ep: dict[int, list[float]] = {}
                for h in history_rows:
                    if h["dataset"] == ds and h["model"] == mdl:
                        by_ep.setdefault(int(h["epoch"]), []).append(float(h["val_macro_f1_pct"]))
                if not by_ep:
                    continue
                eps = sorted(by_ep)
                means = [statistics.mean(by_ep[e]) for e in eps]
                ax_f.plot(eps, means, color=scale_colors[idx % len(scale_colors)], linewidth=1.9, label=_short_model(mdl))
            if best_base:
                by_ep_b: dict[int, list[float]] = {}
                for h in history_rows:
                    if h["dataset"] == ds and h["model"] == best_base:
                        by_ep_b.setdefault(int(h["epoch"]), []).append(float(h["val_macro_f1_pct"]))
                if by_ep_b:
                    eps = sorted(by_ep_b)
                    ax_f.plot(eps, [statistics.mean(by_ep_b[e]) for e in eps],
                              color=BASE_ORANGE, linestyle="--", linewidth=2.0, label=f"{_short_model(best_base)} (Best Base)")
            ax_f.set_xlabel("Epoch")
            ax_f.set_ylabel("Mean Val Macro-F1 (%)")
            ax_f.set_title(f"{ds} — NeSy-CVT Scaling Macro-F1 vs. Best Baseline", pad=10)
            ax_f.legend(loc="lower right", fontsize=8.0)

            for mdl, color, ls in (
                ("nesy_cvt_small", NESY_BLUE, "-"),
                ("nesy_cvt_base", ACCENT_TEAL, "-."),
                ("nesy_cvt_large", ACCENT_PURPLE, "--"),
            ):
                lr_ep: dict[int, list[float]] = {}
                for h in history_rows:
                    if h["dataset"] == ds and h["model"] == mdl and "lr" in h:
                        lr_ep.setdefault(int(h["epoch"]), []).append(float(h["lr"]))
                if lr_ep:
                    eps = sorted(lr_ep)
                    ax_lr.plot(eps, [statistics.mean(lr_ep[e]) for e in eps],
                               color=color, linestyle=ls, linewidth=2.0, label=_short_model(mdl))
            ax_lr.set_xlabel("Epoch")
            ax_lr.set_ylabel("Learning Rate")
            ax_lr.set_title(f"{ds} — Warmup + Cosine LR Schedule", pad=10)
            ax_lr.legend(loc="upper right")
        fig.tight_layout(w_pad=3.0)
        _save_fig(fig, figures_dir / "fig11_scaling_macro_f1_and_lr")
        plt.close(fig)
        generated.append("fig11_scaling_macro_f1_and_lr")

    if _export_plotly_dashboard(ok_rows, agg_rows, figures_dir):
        generated.append("interactive_dashboard.html")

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
    parser = argparse.ArgumentParser(description="Regenerate publication figures and LaTeX tables.")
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
    print(f"Exported {len(figs)} figures (PNG 300 DPI + PDF) and LaTeX/MD tables in {args.input_dir}")


if __name__ == "__main__":
    main()
