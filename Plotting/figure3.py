"""Figure 3: Terrain-guided point-source dispersion, Gaussian stress tests, and paired prediction accuracy."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

from nc_style import (
    B,
    DOUBLE_COL_IN,
    GAIN,
    METHOD_COL,
    MM_TO_IN,
    NPG,
    OUT_MAIN,
    P,
    PLOT_DATA_DIR,
    POINT,
    SEQ_MATRIX,
    SEQ_PLUME,
    add_scalebar,
    annotated_matrix,
    apply_nc_rcparams,
    draw_chengdu_hillshade,
    draw_chengdu_water,
    export_figure,
    figure_panel_tag,
    style_chengdu_map,
)

GAUSS_SCENS = ["near_matched", "short_correlation", "long_correlation", "regional_shift", "high_new_noise"]
GAUSS_NAMES = ["Near matched", "Short range", "Long range", "Regional shift", "High noise"]
PROC_SCENS = ["local_point_sources", "long_transport", "rainfall_triggered"]
PROC_NAMES = ["Local point\nsources", "Long-range\ntransport", "Rainfall-\ntriggered"]


def build_fig3() -> dict:
    apply_nc_rcparams()

    syn = pd.read_csv(PLOT_DATA_DIR / "UQResults/synthetic_comparisons.csv")
    overall = pd.read_csv(PLOT_DATA_DIR / "RevisionValidation/source_process_overall.csv")
    overall = overall.loc[overall.endpoint.eq("mse")].copy()
    spe = pd.read_csv(PLOT_DATA_DIR / "Revision3Checks/source_process_example.csv")
    srcs = pd.read_csv(PLOT_DATA_DIR / "Revision3Checks/source_process_example_sources.csv")
    srcs = srcs.loc[srcs.scenario.eq("local_point_sources") & srcs.realization.eq(0)].copy()

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 162.0 * MM_TO_IN))

    # -----------------------------------------------------------------------
    # Panel a: Full-range terrain-guided point-source plume field + hillshade + histogram
    # -----------------------------------------------------------------------
    ax_a = fig.add_axes([0.065, 0.640, 0.430, 0.285])
    draw_chengdu_hillshade(ax_a, alpha=0.42, zorder=0)
    draw_chengdu_water(ax_a, color="#64748B", lw=0.22, alpha=0.58, zorder=1)

    z_vals = spe["standardized_latent_truth"].to_numpy(float)
    z_min, z_max = float(z_vals.min()), float(z_vals.max())
    # Sort so extreme high-concentration plumes render cleanly on top
    spe_s = spe.sort_values("standardized_latent_truth")
    norm_plume = TwoSlopeNorm(vmin=min(-3.3, z_min), vcenter=0.0, vmax=max(8.6, z_max))
    sc_p = ax_a.scatter(
        spe_s["longitude"],
        spe_s["latitude"],
        c=spe_s["standardized_latent_truth"],
        cmap=SEQ_PLUME,
        norm=norm_plume,
        s=7.0,
        lw=0,
        alpha=0.92,
        rasterized=True,
        zorder=3,
    )
    # Subtle terrain-guided transport arrows from emission sources
    ax_a.quiver(
        srcs["longitude"],
        srcs["latitude"],
        srcs["east_direction"],
        srcs["north_direction"],
        color="#0F172A",
        scale=26,
        width=0.0028,
        headwidth=3.2,
        headlength=3.8,
        alpha=0.65,
        zorder=4,
    )
    ax_a.scatter(
        srcs["longitude"],
        srcs["latitude"],
        marker="^",
        s=19,
        c=NPG["teal"],
        edgecolors="#0F172A",
        linewidths=0.45,
        zorder=5,
        label="Emission source (n = 32)",
    )
    style_chengdu_map(ax_a, show_xlabel=True, show_ylabel=True)
    add_scalebar(ax_a, 25, lat_ref=30.5, x_frac=0.04, y_frac=0.06, fontsize=6.0)
    ax_a.legend(loc="lower right", fontsize=6.1, handletextpad=0.25, frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.88)
    ax_a.set_title("Terrain-guided point-source field (full range, unclipped)", loc="left", pad=5, fontsize=7.6, color="#0F172A")
    figure_panel_tag(fig, 0.012, 0.954, "a")

    # Full-range colorbar + exact piecewise-mapped distribution histogram aligned pixel-for-pixel!
    ax_hist = fig.add_axes([0.075, 0.562, 0.410, 0.030])
    u_vals = norm_plume(z_vals)
    u_bins = np.linspace(0.0, 1.0, 42)
    counts, u_edges = np.histogram(u_vals, bins=u_bins)
    u_centers = 0.5 * (u_edges[:-1] + u_edges[1:])
    bar_cols = [SEQ_PLUME(c) for c in u_centers]
    ax_hist.bar(u_centers, counts, width=(u_edges[1] - u_edges[0]) * 0.90, color=bar_cols, edgecolor="none")
    ax_hist.axvline(0.5, color="#475569", lw=0.6, ls=":")  # Exact z=0 alignment with TwoSlopeNorm!
    ax_hist.set_xlim(0.0, 1.0)
    ax_hist.axis("off")
    ax_hist.text(0.99, 0.90, f"Full range: [{z_min:.2f}, +{z_max:.2f}] (n = 1,000; 0 clipped)", transform=ax_hist.transAxes, ha="right", va="top", fontsize=6.0, color="#334155")

    cax_a = fig.add_axes([0.075, 0.545, 0.410, 0.014])
    cb_a = fig.colorbar(sc_p, cax=cax_a, orientation="horizontal", ticks=[-3, -1, 0, 2, 4, 6, 8])
    cb_a.ax.tick_params(labelsize=6.2, length=2, pad=1.5)
    cb_a.outline.set_linewidth(0.45)
    cb_a.set_label("Standardized latent concentration z (unitless)", fontsize=6.6, labelpad=2)

    # -----------------------------------------------------------------------
    # Panel b: Gaussian truth stress tests (5 scenarios x 6 designs) + right-side mean bars
    # -----------------------------------------------------------------------
    ax_b = fig.add_axes([0.605, 0.625, 0.285, 0.300])
    cols_g = [(n, k) for n in (8000, 16000) for k in (100, 200, 400)]
    mat_g = np.array(
        [
            [
                syn.loc[
                    syn.scenario.eq(s) & syn.candidate_pool_size.eq(n) & syn.budget.eq(k),
                    "expected_mse_reduction_pct",
                ].mean()
                for n, k in cols_g
            ]
            for s in GAUSS_SCENS
        ]
    )
    annotated_matrix(
        ax_b,
        mat_g,
        [f"{n // 1000}k\n{k}" for n, k in cols_g],
        GAUSS_NAMES,
        cmap=SEQ_MATRIX,
        vmin=0.0,
        vmax=40.0,
        fmt=".1f",
        fontsize=6.2,
    )
    ax_b.set_xlabel("Candidate pool N / budget k", fontsize=7.0)
    ax_b.tick_params(axis="x", labelsize=6.3)
    ax_b.tick_params(axis="y", labelsize=6.8)
    ax_b.set_title("Gaussian truth: ΔMSE (%) · 89/90 wins", loc="left", pad=5, fontsize=7.5, color="#0F172A")
    figure_panel_tag(fig, 0.515, 0.954, "b")

    # Right docked bar strip: large-scale (k=200, 400) mean reduction per Gaussian regime
    ax_bbar = fig.add_axes([0.900, 0.625, 0.082, 0.300])
    large_means = [
        syn.loc[
            syn.scenario.eq(s) & syn.candidate_pool_size.isin([8000, 16000]) & syn.budget.isin([200, 400]),
            "expected_mse_reduction_pct",
        ].mean()
        for s in GAUSS_SCENS
    ]
    y_idx = np.arange(len(GAUSS_SCENS))[::-1]
    ax_bbar.barh(y_idx, large_means, height=0.58, color=NPG["coral"], alpha=0.88, edgecolor="none")
    for yi, val in zip(y_idx, large_means):
        ax_bbar.text(val + 1.2, yi, f"{val:.1f}", va="center", ha="left", fontsize=6.1, color="#0F172A")
    ax_bbar.set_xlim(0, 44)
    ax_bbar.set_ylim(-0.5, len(GAUSS_SCENS) - 0.5)
    ax_bbar.set_yticks([])
    ax_bbar.set_xticks([0, 30])
    ax_bbar.tick_params(axis="x", labelsize=6.0)
    ax_bbar.spines["left"].set_color("#94A3B8")
    ax_bbar.set_title("Mean\n(k≥200)", fontsize=6.2, pad=3, color="#475569")

    # -----------------------------------------------------------------------
    # Panel c: Equal-cost MSE reduction vs ALL 3 comparators (split dual-scale forest plot!)
    # -----------------------------------------------------------------------
    bot_y = 0.120
    bot_h = 0.305
    ax_cL = fig.add_axes([0.125, bot_y, 0.210, bot_h])
    ax_cR = fig.add_axes([0.365, bot_y, 0.215, bot_h])

    y_sc = np.array([2, 1, 0], dtype=float)
    for ax_sub in (ax_cL, ax_cR):
        for r_i in range(3):
            if r_i % 2 == 0:
                ax_sub.axhspan(r_i - 0.42, r_i + 0.42, color="#F8FAFC", zorder=0)
        ax_sub.axvline(0.0, color="#475569", lw=0.75, ls="--", zorder=1)

    # Left sub-axis: vs Coverage + route (equal cost, CNY 500)
    for yi, s in zip(y_sc, PROC_SCENS):
        row = overall.loc[
            overall.scenario.eq(s)
            & overall.comparison.eq("equal_cost")
            & overall.sample_cost_cny.eq(500)
            & overall.comparator.eq(B)
        ].iloc[0]
        ax_cL.errorbar(
            row.reduction_pct,
            yi,
            xerr=[[row.reduction_pct - row.mc95_low], [row.mc95_high - row.reduction_pct]],
            fmt="o",
            color=METHOD_COL[P],
            ecolor=METHOD_COL[P],
            markersize=5.2,
            markeredgecolor="white",
            markeredgewidth=0.55,
            capsize=2.6,
            lw=1.35,
            zorder=4,
        )
        ax_cL.text(
            row.mc95_high + 0.55,
            yi,
            f"+{row.reduction_pct:.1f}%",
            va="center",
            ha="left",
            fontsize=6.5,
            fontweight="semibold",
            color=METHOD_COL[P],
        )

    ax_cL.set_xlim(-1.0, 20.5)
    ax_cL.set_ylim(-0.55, 2.55)
    ax_cL.set_yticks(y_sc)
    ax_cL.set_yticklabels(PROC_NAMES, fontsize=6.9, color="#0F172A")
    ax_cL.set_xticks([0, 5, 10, 15])
    ax_cL.set_xlabel("ΔMSE vs coverage (%)", fontsize=7.0)
    ax_cL.set_title("vs Coverage + route", loc="left", pad=4, fontsize=7.1, color=NPG["coral_dark"])

    # Right sub-axis: vs Strong baselines (Pointwise variance & Gain/cost)
    for yi, s in zip(y_sc, PROC_SCENS):
        for comp, dy, mk, col in [
            (POINT, +0.16, "^", METHOD_COL[POINT]),
            (GAIN, -0.16, "D", METHOD_COL[GAIN]),
        ]:
            row = overall.loc[
                overall.scenario.eq(s)
                & overall.comparison.eq("equal_cost")
                & overall.sample_cost_cny.eq(500)
                & overall.comparator.eq(comp)
            ].iloc[0]
            ax_cR.errorbar(
                row.reduction_pct,
                yi + dy,
                xerr=[[row.reduction_pct - row.mc95_low], [row.mc95_high - row.reduction_pct]],
                fmt=mk,
                color=col,
                ecolor=col,
                markersize=4.6,
                markeredgecolor="white",
                markeredgewidth=0.45,
                capsize=2.3,
                lw=1.2,
                zorder=4,
            )
            if row.reduction_pct >= 0:
                ax_cR.text(row.mc95_high + 0.22, yi + dy, f"+{row.reduction_pct:.2f}%", va="center", ha="left", fontsize=6.0, color=col)
            else:
                ax_cR.text(row.mc95_low - 0.22, yi + dy, f"{row.reduction_pct:.2f}%", va="center", ha="right", fontsize=6.0, color=col)

    ax_cR.set_xlim(-5.8, 4.4)
    ax_cR.set_ylim(-0.55, 2.55)
    ax_cR.set_yticks(y_sc)
    ax_cR.set_yticklabels([])
    ax_cR.tick_params(axis="y", length=0)
    ax_cR.spines["left"].set_visible(False)
    ax_cR.set_xticks([-4, -2, 0, 2, 4])
    ax_cR.set_xlabel("ΔMSE vs strong baselines (%)", fontsize=7.0)
    ax_cR.set_title("vs Strong baselines (equal cost)", loc="left", pad=4, fontsize=7.1, color="#0F172A")

    fig.text(0.125, 0.456, "Point-source equal-cost ΔMSE (CNY 500/site; 95% MC CI)", fontsize=7.5, color="#0F172A")
    figure_panel_tag(fig, 0.012, 0.472, "c")

    # -----------------------------------------------------------------------
    # Panel d: Equal-sample vs Equal-cost consistency (vs Coverage + route)
    # -----------------------------------------------------------------------
    ax_d = fig.add_axes([0.665, bot_y, 0.310, bot_h])
    for r_i in range(3):
        if r_i % 2 == 0:
            ax_d.axhspan(r_i - 0.42, r_i + 0.42, color="#F8FAFC", zorder=0)
    ax_d.axvline(0.0, color="#475569", lw=0.75, ls="--", zorder=1)

    for yi, s in zip(y_sc, PROC_SCENS):
        for comp_type, dy, mk, col, lab in [
            ("equal_count", +0.16, "s", NPG["navy"], "Equal samples (k = 100, 200, 400)"),
            ("equal_cost", -0.16, "o", NPG["coral"], "Equal cost (CNY 500/site)"),
        ]:
            sub = overall.loc[overall.scenario.eq(s) & overall.comparison.eq(comp_type) & overall.comparator.eq(B)]
            if comp_type == "equal_cost":
                sub = sub.loc[sub.sample_cost_cny.eq(500)]
            row = sub.iloc[0]
            # Lollipop stem from 0 to mean
            ax_d.plot([0, row.reduction_pct], [yi + dy, yi + dy], color=col, lw=1.8, alpha=0.28, zorder=2)
            ax_d.errorbar(
                row.reduction_pct,
                yi + dy,
                xerr=[[row.reduction_pct - row.mc95_low], [row.mc95_high - row.reduction_pct]],
                fmt=mk,
                color=col,
                ecolor=col,
                markersize=5.0,
                markeredgecolor="white",
                markeredgewidth=0.5,
                capsize=2.4,
                lw=1.25,
                zorder=4,
                label=lab if yi == 2 else None,
            )
            ax_d.text(
                row.mc95_high + 0.45,
                yi + dy,
                f"+{row.reduction_pct:.1f}%",
                va="center",
                ha="left",
                fontsize=6.3,
                fontweight="semibold",
                color=col,
            )

    ax_d.set_xlim(-0.8, 19.8)
    ax_d.set_ylim(-0.55, 2.55)
    ax_d.set_yticks(y_sc)
    ax_d.set_yticklabels(["Local", "Long", "Rain"], fontsize=6.9, color="#0F172A")
    ax_d.set_xticks([0, 5, 10, 15])
    ax_d.set_xlabel("MSE reduction vs coverage + route (%)", fontsize=7.0)
    ax_d.set_title("Equal-sample vs equal-cost consistency", loc="left", pad=5, fontsize=7.6, color="#0F172A")
    figure_panel_tag(fig, 0.600, 0.472, "d")

    # Unified bottom legend for panels c & d
    leg_h = [
        Line2D([0], [0], marker="o", ls="-", color=METHOD_COL[P], ms=4.8, mec="white", lw=1.2, label="vs Coverage + route (equal cost)"),
        Line2D([0], [0], marker="s", ls="-", color=NPG["navy"], ms=4.5, mec="white", lw=1.2, label="vs Coverage + route (equal samples)"),
        Line2D([0], [0], marker="^", ls="-", color=METHOD_COL[POINT], ms=4.8, mec="white", lw=1.2, label="vs Pointwise variance + route"),
        Line2D([0], [0], marker="D", ls="-", color=METHOD_COL[GAIN], ms=4.5, mec="white", lw=1.2, label="vs Gain/cost + route"),
    ]
    fig.legend(
        handles=leg_h,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.010),
        ncol=2,
        fontsize=6.6,
        columnspacing=1.8,
        labelspacing=0.3,
        handlelength=1.5,
    )

    return export_figure(
        fig,
        OUT_MAIN,
        "Figure_3",
        meta={
            "description": "Full-range terrain-guided point-source field, Gaussian truth stress tests, and paired 3-comparator equal-cost/equal-sample MSE gains.",
            "sources": [
                "Revision3Checks/source_process_example.csv",
                "Revision3Checks/source_process_example_sources.csv",
                "StrengthenedValidation/terrain_3arcsec.npz",
                "UQResults/synthetic_comparisons.csv",
                "RevisionValidation/source_process_overall.csv",
            ],
        },
    )


if __name__ == "__main__":
    build_fig3()
