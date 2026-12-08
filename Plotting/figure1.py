"""Figure 1: Paired spatial variance reduction and multi-scale regional information gains."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from nc_style import (
    B,
    DERIVED_DIR,
    DIV_NPG,
    DOUBLE_COL_IN,
    GAIN,
    METHOD_COL,
    METHOD_MARKER,
    METHOD_SHORT,
    MM_TO_IN,
    NPG,
    OUT_MAIN,
    P,
    PLOT_DATA_DIR,
    POINT,
    RULES_4,
    SEQ_MATRIX,
    SEQ_VAR,
    add_scalebar,
    annotated_matrix,
    apply_nc_rcparams,
    draw_chengdu_hillshade,
    draw_chengdu_water,
    export_figure,
    figure_panel_tag,
    style_chengdu_map,
)


def build_fig1() -> dict:
    apply_nc_rcparams()

    pv = pd.read_csv(DERIVED_DIR / "paired_variance_bank0_N16k_k200.csv")
    mbs = pd.read_csv(PLOT_DATA_DIR / "UQResults/model_budget_summary.csv")
    curves = pd.read_csv(PLOT_DATA_DIR / "RevisionValidation/pointwise_curves.csv")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 148.0 * MM_TO_IN))

    # -----------------------------------------------------------------------
    # Top row (a, b, c): Paired target-level variance maps (Bank 0, N=16k, k=200)
    # -----------------------------------------------------------------------
    map_w = 0.270
    map_h = 0.228
    map_y = 0.678
    xs_map = [0.058, 0.372, 0.702]

    ax_a = fig.add_axes([xs_map[0], map_y, map_w, map_h])
    ax_b = fig.add_axes([xs_map[1], map_y, map_w, map_h])
    ax_c = fig.add_axes([xs_map[2], map_y, map_w, map_h])

    mean_base = pv[B].mean()
    mean_info = pv[P].mean()
    red_bank0 = 100.0 * (1.0 - mean_info / mean_base)
    n_win = int((pv["baseline_minus_information"] > 0).sum())
    n_lose = int((pv["baseline_minus_information"] < 0).sum())

    # Panel a: Coverage + route baseline remaining variance
    draw_chengdu_hillshade(ax_a, alpha=0.22, zorder=0)
    draw_chengdu_water(ax_a, color="#94A3B8", lw=0.20, alpha=0.55, zorder=1)
    # Sort so high-variance pockets draw on top and remain immediately visible
    pv_b = pv.sort_values(B)
    sc_var = ax_a.scatter(
        pv_b["longitude"],
        pv_b["latitude"],
        c=pv_b[B],
        cmap=SEQ_VAR,
        vmin=0.0,
        vmax=0.95,
        s=5.5,
        lw=0,
        rasterized=True,
        zorder=3,
    )
    style_chengdu_map(ax_a, show_xlabel=True, show_ylabel=True)
    add_scalebar(ax_a, 25, lat_ref=30.5, x_frac=0.04, y_frac=0.06, fontsize=6.0)
    ax_a.set_title("Coverage + route (baseline)", loc="left", pad=4.5, fontsize=7.6, color="#0F172A")
    ax_a.text(
        0.97,
        0.95,
        f"Mean J = {mean_base:.3f}",
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=6.4,
        fontweight="semibold",
        color="#1E293B",
        bbox={"facecolor": "white", "edgecolor": "#CBD5E1", "lw": 0.45, "alpha": 0.9, "pad": 1.6},
    )
    figure_panel_tag(fig, 0.012, 0.948, "a")

    # Panel b: Information rule remaining variance (shared extent & colorbar)
    draw_chengdu_hillshade(ax_b, alpha=0.22, zorder=0)
    draw_chengdu_water(ax_b, color="#94A3B8", lw=0.20, alpha=0.55, zorder=1)
    pv_p = pv.sort_values(P)
    ax_b.scatter(
        pv_p["longitude"],
        pv_p["latitude"],
        c=pv_p[P],
        cmap=SEQ_VAR,
        vmin=0.0,
        vmax=0.95,
        s=5.5,
        lw=0,
        rasterized=True,
        zorder=3,
    )
    style_chengdu_map(ax_b, show_xlabel=True, show_ylabel=False)
    ax_b.set_title("Information rule (proposed)", loc="left", pad=4.5, fontsize=7.6, color=NPG["coral_dark"])
    ax_b.text(
        0.97,
        0.95,
        f"Mean J = {mean_info:.3f} (−{red_bank0:.1f}%)",
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=6.4,
        fontweight="semibold",
        color=NPG["coral_dark"],
        bbox={"facecolor": "white", "edgecolor": NPG["salmon"], "lw": 0.55, "alpha": 0.94, "pad": 1.6},
    )
    figure_panel_tag(fig, 0.354, 0.948, "b")

    # Shared colorbar beneath panels a & b (clear of 103°E–105°E tick labels!)
    cax_ab = fig.add_axes([0.145, 0.592, 0.415, 0.016])
    cb_ab = fig.colorbar(sc_var, cax=cax_ab, orientation="horizontal", extend="max", ticks=[0.0, 0.25, 0.50, 0.75, 0.95])
    cb_ab.ax.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "0.95"])
    cb_ab.ax.tick_params(labelsize=6.4, length=2, pad=1.5)
    cb_ab.outline.set_linewidth(0.45)
    cb_ab.set_label(r"Remaining latent variance at target (standardized response$^2$; Bank 0, N = 16,000, k = 200)", fontsize=6.5, labelpad=2.2)

    # Panel c: Paired spatial difference (Baseline - Information)
    draw_chengdu_hillshade(ax_c, alpha=0.18, zorder=0)
    draw_chengdu_water(ax_c, color="#94A3B8", lw=0.20, alpha=0.55, zorder=1)
    pv_d = pv.sort_values("baseline_minus_information", key=lambda s: s.abs())
    norm_d = TwoSlopeNorm(vmin=-0.45, vcenter=0.0, vmax=0.65)
    sc_diff = ax_c.scatter(
        pv_d["longitude"],
        pv_d["latitude"],
        c=pv_d["baseline_minus_information"],
        cmap=DIV_NPG,
        norm=norm_d,
        s=6.0,
        lw=0,
        rasterized=True,
        zorder=3,
    )
    style_chengdu_map(ax_c, show_xlabel=True, show_ylabel=False)
    ax_c.set_title("Paired gain (baseline − information)", loc="left", pad=4.5, fontsize=7.6, color="#0F172A")
    ax_c.text(
        0.03,
        0.95,
        f"Info lower: {n_win}/1,000\nBase lower: {n_lose}/1,000",
        transform=ax_c.transAxes,
        ha="left",
        va="top",
        fontsize=6.1,
        color="#0F172A",
        bbox={"facecolor": "white", "edgecolor": "#CBD5E1", "lw": 0.45, "alpha": 0.92, "pad": 1.6},
    )
    figure_panel_tag(fig, 0.684, 0.948, "c")

    # Diverging colorbar beneath panel c
    cax_c = fig.add_axes([0.712, 0.592, 0.250, 0.016])
    cb_c = fig.colorbar(sc_diff, cax=cax_c, orientation="horizontal", extend="both", ticks=[-0.4, -0.2, 0.0, 0.3, 0.6])
    cb_c.ax.tick_params(labelsize=6.3, length=2, pad=1.5)
    cb_c.outline.set_linewidth(0.45)
    cb_c.set_label("← Baseline lower   |   Information lower →", fontsize=6.4, labelpad=2.2)

    # -----------------------------------------------------------------------
    # Bottom row (d, e, f): Multi-scale matrix + variance & support trajectories
    # -----------------------------------------------------------------------
    bot_y = 0.130
    bot_h = 0.320

    # Panel d: 5 x 6 variance-reduction heatmap (3-bank mean; mark 2 exceptions)
    ax_d = fig.add_axes([0.072, bot_y, 0.285, bot_h])
    piv_m = mbs.pivot(index="candidate_pool_size", columns="budget", values="mean_variance_reduction_pct")
    piv_all3 = mbs.pivot(index="candidate_pool_size", columns="budget", values="all3_banks_lower_variance")
    exceptions = ~piv_all3.to_numpy(bool)

    im_d = annotated_matrix(
        ax_d,
        piv_m.to_numpy(float),
        [str(c) for c in piv_m.columns],
        [f"{n // 1000}k" for n in piv_m.index],
        cmap=SEQ_MATRIX,
        vmin=0.0,
        vmax=30.0,
        fmt=".1f",
        fontsize=6.4,
        markers=exceptions,
    )
    ax_d.set_xlabel("Sample budget k (sites)", fontsize=7.2)
    ax_d.set_ylabel("Candidate pool size N", fontsize=7.2)
    ax_d.set_title("Mean ΔJ vs coverage (%) · 88/90 wins", loc="left", pad=5, fontsize=7.6, color="#0F172A")
    ax_d.text(
        0.5,
        -0.25,
        "* 2/3 banks improved (28/30 cells: all 3 banks)",
        transform=ax_d.transAxes,
        ha="center",
        va="top",
        fontsize=6.1,
        color="#475569",
    )
    figure_panel_tag(fig, 0.012, 0.486, "d")

    # Panel e: Remaining normalized variance curve (N = 16,000) with 3-bank spread
    ax_e = fig.add_axes([0.440, bot_y, 0.230, bot_h])
    sub16 = curves.loc[curves.candidate_pool_size.eq(16000) & curves.method.isin(RULES_4)]
    ax_e.axvline(200, color="#CBD5E1", lw=0.75, ls="--", zorder=0)
    for m in [B, POINT, GAIN, P]:
        qm = sub16.loc[sub16.method.eq(m)]
        # Faint individual bank curves
        for _, grp in qm.groupby("bank"):
            grp = grp.sort_values("n_sampled")
            ax_e.plot(grp["n_sampled"], grp["normalized_variance"], color=METHOD_COL[m], lw=0.45, alpha=0.25, zorder=1)
        # Bold 3-bank mean
        mean_df = qm.groupby("n_sampled", as_index=False)["normalized_variance"].mean().sort_values("n_sampled")
        lw = 1.65 if m in (P, B) else 1.15
        ms = 3.2 if m in (P, B) else 2.6
        ax_e.plot(
            mean_df["n_sampled"],
            mean_df["normalized_variance"],
            color=METHOD_COL[m],
            marker=METHOD_MARKER[m],
            markersize=ms,
            markevery=40,
            markeredgecolor="white",
            markeredgewidth=0.35,
            lw=lw,
            zorder=4 if m == P else 3,
            label=METHOD_SHORT[m],
        )

    # Annotate k=200 three-bank mean gap (placed cleanly above curves)
    b200 = sub16.loc[sub16.method.eq(B) & sub16.n_sampled.eq(200), "normalized_variance"].mean()
    p200 = sub16.loc[sub16.method.eq(P) & sub16.n_sampled.eq(200), "normalized_variance"].mean()
    ax_e.annotate(
        "",
        xy=(200, p200 + 0.012),
        xytext=(200, b200 - 0.012),
        arrowprops={"arrowstyle": "<->", "color": NPG["coral_dark"], "lw": 0.85},
        zorder=6,
    )
    ax_e.annotate(
        "−27.2%\n(3-bank)",
        xy=(203, 0.5 * (b200 + p200)),
        xytext=(255, 0.53),
        fontsize=6.3,
        fontweight="semibold",
        color=NPG["coral_dark"],
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": NPG["coral_dark"], "lw": 0.65, "connectionstyle": "arc3,rad=0.18"},
        zorder=7,
    )

    ax_e.set_xlim(-10, 415)
    ax_e.set_ylim(0.14, 1.03)
    ax_e.set_xticks([0, 100, 200, 300, 400])
    ax_e.set_xlabel("Sample budget k (sites)", fontsize=7.2)
    ax_e.set_ylabel(r"Remaining variance $J / J_0$", fontsize=7.2)
    ax_e.set_title("Variance trajectory (N = 16,000)", loc="left", pad=5, fontsize=7.6, color="#0F172A")
    figure_panel_tag(fig, 0.376, 0.486, "e")

    # Panel f: Weighted support index F (N = 16,000) + tight zoomed inset around k=200
    ax_f = fig.add_axes([0.750, bot_y, 0.230, bot_h])
    ax_f.axvline(200, color="#CBD5E1", lw=0.75, ls="--", zorder=0)
    for m in [B, POINT, GAIN, P]:
        qm = sub16.loc[sub16.method.eq(m)]
        mean_df = qm.groupby("n_sampled", as_index=False)["coverage_weight"].mean().sort_values("n_sampled")
        lw = 1.65 if m in (P, B) else 1.15
        ms = 3.1 if m in (P, B) else 2.5
        ax_f.plot(
            mean_df["n_sampled"],
            mean_df["coverage_weight"],
            color=METHOD_COL[m],
            marker=METHOD_MARKER[m],
            markersize=ms,
            markevery=40,
            markeredgecolor="white",
            markeredgewidth=0.35,
            lw=lw,
            zorder=4 if m == P else 3,
        )
    ax_f.set_xlim(-10, 415)
    ax_f.set_ylim(-0.002, 0.048)
    ax_f.set_xticks([0, 100, 200, 300, 400])
    ax_f.set_xlabel("Sample budget k (sites)", fontsize=7.2)
    ax_f.set_ylabel("Weighted survey support F", fontsize=7.2)
    ax_f.set_title("Survey support (N = 16,000)", loc="left", pad=5, fontsize=7.6, color="#0F172A")
    figure_panel_tag(fig, 0.684, 0.486, "f")

    # Crisp relative support inset at k=200 showing >99.3% retention (floating well above diagonal F line!)
    ins_f = inset_axes(
        ax_f,
        width="50%",
        height="31%",
        loc="upper left",
        bbox_to_anchor=(0.12, 0.14, 0.86, 0.84),
        bbox_transform=ax_f.transAxes,
        borderpad=0.15,
    )
    ins_f.patch.set_facecolor("white")
    ins_f.patch.set_alpha(0.95)
    f_b200 = sub16.loc[sub16.method.eq(B) & sub16.n_sampled.eq(200), "coverage_weight"].mean()
    ratios = []
    cols_r = []
    labs_r = ["Info", "G/c", "PtV", "Base"]
    for m in [P, GAIN, POINT, B]:
        fm = sub16.loc[sub16.method.eq(m) & sub16.n_sampled.eq(200), "coverage_weight"].mean()
        ratios.append(100.0 * fm / f_b200)
        cols_r.append(METHOD_COL[m])
    ins_f.bar(range(4), ratios, width=0.58, color=cols_r, edgecolor="white", lw=0.4)
    ins_f.axhline(100.0, color="#475569", lw=0.55, ls=":")
    ins_f.set_ylim(98.5, 100.5)
    ins_f.set_xticks(range(4))
    ins_f.set_xticklabels(labs_r, fontsize=6.0)
    ins_f.set_yticks([99, 100])
    ins_f.tick_params(labelsize=6.0, length=1.6, pad=1.2)
    ins_f.set_title(r"$F / F_{\mathrm{base}}$ at k = 200 (%)", fontsize=6.0, pad=2.0, color="#334155")
    ins_f.spines["top"].set_visible(False)
    ins_f.spines["right"].set_visible(False)

    # Shared bottom legend across e & f
    leg_handles = [
        Line2D(
            [0],
            [0],
            color=METHOD_COL[m],
            marker=METHOD_MARKER[m],
            ms=4.2,
            mec="white",
            mew=0.35,
            lw=1.4,
            label=METHOD_SHORT[m],
        )
        for m in [P, GAIN, POINT, B]
    ]
    fig.legend(
        handles=leg_handles,
        loc="lower center",
        bbox_to_anchor=(0.68, 0.012),
        ncol=4,
        fontsize=6.8,
        columnspacing=1.1,
        handlelength=1.6,
        handletextpad=0.35,
    )

    return export_figure(
        fig,
        OUT_MAIN,
        "Figure_1",
        meta={
            "description": "Paired regional spatial variance maps (Bank 0, N=16,000, k=200) and multi-scale variance/support gains.",
            "sources": [
                "04_派生绘图数据_Derived_Data/paired_variance_bank0_N16k_k200.csv",
                "UQResults/model_budget_summary.csv",
                "RevisionValidation/pointwise_curves.csv",
                "SourceData/osm_display_geometries.npz",
            ],
        },
    )


if __name__ == "__main__":
    build_fig1()
