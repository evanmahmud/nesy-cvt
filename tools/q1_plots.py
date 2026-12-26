#!/usr/bin/env python3
"""Publication-grade figure, LaTeX table, and Markdown report exporter for NeSy-CVT.

Properly aggregates multi-seed / K-fold runs by (dataset, model) to produce clean,
Nature/CVPR-quality Matplotlib (300-DPI PNG + vector PDF) figures with Mean ± SD
error bars, shaded ±1 SD learning curves, non-overlapping Pareto frontier labels,
and an optional interactive Plotly HTML dashboard (if plotly is installed).
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

# Okabe-Ito colorblind-safe publication palette
NESY_BLUE = "#0072B2"
NESY_LIGHT = "#56B4E9"
BASE_ORANGE = "#D55E00"
BASE_LIGHT = "#E69F00"
ACCENT_TEAL = "#009E73"
TEXT_DARK = "#1F2937"
GRID_GRAY = "#E5E7EB"


def _apply_q1_style(plt) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlecolor": TEXT_DARK,
            "axes.labelsize": 10.5,
            "axes.labelcolor": TEXT_DARK,
            "axes.edgecolor": "#9CA3AF",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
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


def _model_color(model_name: str) -> str:
    return NESY_BLUE if model_name.startswith("nesy_cvt_") else BASE_ORANGE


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
        vram_alloc = [float(x.get("peak_vram_gb", 0.0)) for x in grp]
        vram_rsv = [float(x.get("peak_reserved_gb", 0.0)) for x in grp]
        ram_pk = [float(x.get("peak_ram_gb", 0.0)) for x in grp]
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
                "epoch_s_mean": round(ep_m, 2),
                "epoch_s_std": round(ep_s, 2),
                "img_s_mean": round(sp_m, 1),
                "img_s_std": round(sp_s, 1),
                "peak_vram_gb": round(max(vram_alloc), 2),
                "peak_reserved_gb": round(max(vram_rsv), 2),
                "peak_ram_gb": round(max(ram_pk), 1),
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
        "| Dataset | Model | n | Params (M) | Best Top-1 (%) | Best Macro-F1 (%) | Epoch (s) | Img/s | Peak VRAM (GB) | Peak RAM (GB) |",
        "| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for r in agg_rows:
        t1 = f"{r['top1_mean']:.2f} ± {r['top1_std']:.2f}" if r["n_runs"] > 1 else f"{r['top1_mean']:.2f}"
        f1 = f"{r['mf1_mean']:.2f} ± {r['mf1_std']:.2f}" if r["n_runs"] > 1 else f"{r['mf1_mean']:.2f}"
        md_lines.append(
            f"| {r['dataset']} | {r['label']} | {r['n_runs']} | {r['params_m']:.2f} | "
            f"{t1} | {f1} | {r['epoch_s_mean']:.2f} | {r['img_s_mean']:.0f} | "
            f"{r['peak_vram_gb']:.2f} | {r['peak_ram_gb']:.1f} |"
        )
    (tables_dir / "pilot_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Controlled benchmark summary (Mean $\pm$ SD across repeated runs) on RTX 5070 (12\,GB).}",
        r"\label{tab:nesy_cvt_benchmark}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Dataset & Model & $n$ & Params (M) & Top-1 (\%) & Macro-F1 (\%) & Epoch (s) & VRAM (GB) & RAM (GB) \\",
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
            f"{r['epoch_s_mean']:.2f} & {r['peak_vram_gb']:.2f} & {r['peak_ram_gb']:.1f} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (tables_dir / "pilot_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def _export_plotly_dashboard(
    agg_rows: list[dict[str, Any]],
    history_rows: list[dict[str, Any]],
    figures_dir: Path,
) -> bool:
    """Optionally export a rich interactive Plotly HTML dashboard if plotly is installed."""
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

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            f"{ds} — Best Val Top-1 (% ± SD)",
            f"{ds} — Best Macro-F1 (% ± SD)",
            "Parameter Efficiency (Params M vs. Top-1 %)",
            "Peak GPU VRAM (GB)",
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.10,
    )

    labels = [r["label"] for r in sub]
    colors = [NESY_BLUE if r["is_nesy"] else BASE_ORANGE for r in sub]

    fig.add_trace(
        go.Bar(
            x=labels,
            y=[r["top1_mean"] for r in sub],
            error_y=dict(type="data", array=[r["top1_std"] for r in sub]),
            marker_color=colors,
            name="Top-1 (%)",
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
            name="Macro-F1 (%)",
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
                text=[r["label"] for r in g],
                textposition="top center",
                marker=dict(size=12, color=color, symbol=sym, line=dict(width=1, color="white")),
                name=group_name,
            ),
            row=2,
            col=1,
        )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=[r["peak_vram_gb"] for r in sub],
            marker_color=colors,
            name="Peak VRAM (GB)",
            showlegend=False,
        ),
        row=2,
        col=2,
    )
    fig.update_layout(
        title_text=f"NeSy-CVT Interactive Benchmark Dashboard — {ds}",
        template="plotly_white",
        height=850,
        font=dict(family="Inter, DejaVu Sans, sans-serif", size=12),
    )
    fig.update_xaxes(tickangle=-32, row=1, col=1)
    fig.update_xaxes(tickangle=-32, row=1, col=2)
    fig.update_xaxes(tickangle=-32, row=2, col=2)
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
        from matplotlib.patches import Patch
    except ModuleNotFoundError:
        print(
            "  [WARN] matplotlib not installed; skipping figure generation. "
            "Install with `pip install matplotlib` and re-run `python tools/q1_plots.py`.",
            flush=True,
        )
        return []

    _apply_q1_style(plt)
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
            labels = [r["label"] for r in sub]

            ax.barh(y_pos, vals, xerr=errs, color=colors, alpha=0.92, height=0.68,
                    error_kw=dict(ecolor="#374151", lw=1.1, capsize=2.5))
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels)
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

    # Figure 2: Clean Aggregated Epoch Time & Throughput (Mean ± SD)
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

    # Figure 3: Aggregated Peak GPU VRAM Profile (1 bar per model)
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
                ax_l.fill_between(
                    eps,
                    [m - s for m, s in zip(l_mean, l_std)],
                    [m + s for m, s in zip(l_mean, l_std)],
                    color=color,
                    alpha=0.10,
                )
                ax_a.plot(eps, a_mean, color=color, linestyle=ls, linewidth=lw, label=_short_model(mdl))
                ax_a.fill_between(
                    eps,
                    [m - s for m, s in zip(a_mean, a_std)],
                    [m + s for m, s in zip(a_mean, a_std)],
                    color=color,
                    alpha=0.10,
                )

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

    # Figure 5: Clean Pareto Frontier — Params (M) vs Top-1 (%) with ±SD & Log-X Scale
    for ds in datasets:
        sub = [r for r in agg_rows if r["dataset"] == ds]
        fig, ax = plt.subplots(figsize=(10.5, 6.2))
        nesy_pts = sorted([r for r in sub if r["is_nesy"]], key=lambda x: x["params_m"])
        if len(nesy_pts) >= 2:
            ax.plot(
                [r["params_m"] for r in nesy_pts],
                [r["top1_mean"] for r in nesy_pts],
                color=NESY_BLUE,
                linestyle="-",
                linewidth=1.5,
                alpha=0.55,
                zorder=2,
            )

        for r in sub:
            color = NESY_BLUE if r["is_nesy"] else BASE_ORANGE
            marker = "o" if r["is_nesy"] else "^"
            ax.errorbar(
                r["params_m"],
                r["top1_mean"],
                yerr=r["top1_std"],
                fmt="none",
                ecolor=color,
                alpha=0.55,
                elinewidth=1.2,
                capsize=3,
                zorder=3,
            )
            ax.scatter(
                r["params_m"],
                r["top1_mean"],
                s=max(90.0, r["peak_vram_gb"] * 40.0),
                marker=marker,
                color=color,
                edgecolors="white",
                linewidths=1.0,
                alpha=0.95,
                zorder=4,
            )

        # Spread labels cleanly to avoid overlap on tight parameter tiers
        label_offsets = {
            "nesy_cvt_nano": (0, -16),
            "densenet121": (0, 12),
            "nesy_cvt_tiny": (0, 12),
            "nesy_cvt_small": (0, 13),
            "resnet50": (-24, -15),
            "convnext_tiny": (12, -13),
            "swin_t": (12, -6),
            "resnet101": (-30, 8),
            "nesy_cvt_base": (0, 13),
            "swin_s": (12, 8),
            "convnext_small": (12, -14),
            "swin_b": (-26, 10),
            "convnext_base": (10, -14),
            "nesy_cvt_large": (0, 14),
            "nesy_cvt_xl": (-10, -17),
        }
        for r in sub:
            dx, dy = label_offsets.get(r["model"], (8, 8))
            ax.annotate(
                f"{r['label']}\n{r['top1_mean']:.2f}%",
                (r["params_m"], r["top1_mean"]),
                textcoords="offset points",
                xytext=(dx, dy),
                ha="center",
                fontsize=7.3,
                color=TEXT_DARK,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.75),
            )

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

    if _export_plotly_dashboard(agg_rows, history_rows, figures_dir):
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
    parser = argparse.ArgumentParser(description="Regenerate Q1 publication figures and LaTeX tables.")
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
    print(f"Exported {len(figs)} clean Q1 figures (PNG 300 DPI + PDF) and LaTeX/MD tables in {args.input_dir}")


if __name__ == "__main__":
    main()
