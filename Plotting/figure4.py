"""Figure 4: Independent urban-stream validation in Dead Run (2D anatomy, 1D placement, accuracy & resources)."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from nc_style import (
    B,
    DERIVED_DIR,
    DIV_NPG,
    DOUBLE_COL_IN,
    EXT_ORDER,
    GAIN,
    MAXIMIN,
    METHOD_COL,
    METHOD_MARKER,
    METHOD_SHORT,
    MM_TO_IN,
    NPG,
    OUT_MAIN,
    P,
    PLOT_DATA_DIR,
    POINT,
    RAND,
    add_scalebar,
    annotated_matrix,
    apply_nc_rcparams,
    export_figure,
    figure_panel_tag,
)


def build_fig4() -> dict:
    apply_nc_rcparams()

    tracks = pd.read_csv(DERIVED_DIR / "deadrun_station_tracks_fold0.csv")
    overall = pd.read_csv(PLOT_DATA_DIR / "ExternalValidation/overall_metrics.csv")
    overall = overall.loc[overall.kernel.eq("historical_signature")].copy()
    by_ci = pd.read_csv(PLOT_DATA_DIR / "ExternalValidation/results_by_campaign_ion.csv")
    by_ci = by_ci.loc[by_ci.kernel.eq("historical_signature")].copy()
    supp = pd.read_csv(PLOT_DATA_DIR / "ExternalValidation/support_comparisons.csv")
    supp = (
        supp.loc[supp.kernel.eq("historical_signature")]
        .groupby(["method", "n_sampled"], as_index=False)
        .mean(numeric_only=True)
    )

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 174.0 * MM_TO_IN))

    # -----------------------------------------------------------------------
    # Panel a: Real 2D geographic stream course of Dead Run (Baltimore, MD)
    # -----------------------------------------------------------------------
    ax_a = fig.add_axes([0.078, 0.700, 0.375, 0.245])
    spine = tracks.loc[tracks.role.eq("stream_station")].sort_values("chainage_m")
    held = tracks.loc[tracks.role.eq("held_out")].sort_values("chainage_m")
    sel_p = tracks.loc[tracks.role.eq(P)].sort_values("chainage_m")
    sel_b = tracks.loc[tracks.role.eq(B)].sort_values("chainage_m")

    # Subtle urban stream channel spine (NPG Sky Cyan + Deep Navy core)
    ax_a.plot(spine["Longitude"], spine["Latitude"], color=NPG["cyan"], lw=2.3, alpha=0.55, solid_capstyle="round", zorder=1)
    ax_a.plot(spine["Longitude"], spine["Latitude"], color=NPG["navy"], lw=0.75, alpha=0.80, zorder=2)
    # Held-out stations along stream
    ax_a.scatter(
        held["Longitude"],
        held["Latitude"],
        s=14,
        facecolors="white",
        edgecolors="#64748B",
        linewidths=0.75,
        zorder=3,
        label="Held-out (n = 20)",
    )
    # Offset Coverage+route slightly NW and Info rule slightly SE where overlapping so BOTH stay visible
    ax_a.scatter(
        sel_b["Longitude"] - 0.00045,
        sel_b["Latitude"] + 0.00045,
        s=30,
        marker="s",
        c=METHOD_COL[B],
        edgecolors="white",
        lw=0.45,
        zorder=4,
        label="Coverage + route (10)",
    )
    ax_a.scatter(
        sel_p["Longitude"] + 0.00045,
        sel_p["Latitude"] - 0.00045,
        s=34,
        marker="o",
        c=METHOD_COL[P],
        edgecolors="white",
        lw=0.45,
        zorder=5,
        label="Information rule (10)",
    )
    # Mark common downstream origin (0 km, USGS 01589330)
    origin = spine.iloc[0]
    ax_a.scatter([origin["Longitude"]], [origin["Latitude"]], marker="*", s=64, c=NPG["teal"], edgecolors="#0F172A", lw=0.45, zorder=6)
    ax_a.annotate(
        "Origin (0 km)\nUSGS 01589330",
        xy=(origin["Longitude"], origin["Latitude"]),
        xytext=(-76.724, 39.3025),
        fontsize=6.0,
        color="#0F172A",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.55},
        zorder=7,
    )
    # Highlight 2.35 km cutoff of Coverage + route (clean open top-left margin!)
    b_max_row = sel_b.iloc[-1]
    ax_a.annotate(
        "Coverage max\n(2.35 km)",
        xy=(b_max_row["Longitude"], b_max_row["Latitude"]),
        xytext=(-76.7420, 39.3142),
        fontsize=6.0,
        color=METHOD_COL[B],
        fontweight="semibold",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": METHOD_COL[B], "lw": 0.6, "connectionstyle": "arc3,rad=0.15"},
        zorder=7,
    )
    # Highlight 5.75 km headwater reach of Information rule
    p_max_row = sel_p.iloc[-1]
    ax_a.annotate(
        "Info max\n(5.75 km)",
        xy=(p_max_row["Longitude"], p_max_row["Latitude"]),
        xytext=(-76.734, 39.2932),
        fontsize=6.0,
        color=METHOD_COL[P],
        fontweight="semibold",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": METHOD_COL[P], "lw": 0.55},
        zorder=7,
    )

    ax_a.set_xlim(-76.749, -76.713)
    ax_a.set_ylim(39.288, 39.318)
    ax_a.set_aspect(1.0 / math.cos(math.radians(39.3)))
    for sp in ("top", "right", "left", "bottom"):
        ax_a.spines[sp].set_visible(True)
        ax_a.spines[sp].set_linewidth(0.55)
        ax_a.spines[sp].set_color("#475569")
    ax_a.set_xticks([-76.745, -76.730, -76.715])
    ax_a.set_xticklabels(["76.745°W", "76.730°W", "76.715°W"], fontsize=6.1)
    ax_a.set_yticks([39.290, 39.303, 39.316])
    ax_a.set_yticklabels(["39.290°N", "39.303°N", "39.316°N"], fontsize=6.1)
    add_scalebar(ax_a, 1, lat_ref=39.3, x_frac=0.68, y_frac=0.07, fontsize=6.0)
    ax_a.set_title("Dead Run stream (Baltimore, MD)", loc="left", pad=5, fontsize=7.6, color="#0F172A")
    figure_panel_tag(fig, 0.012, 0.968, "a")

    # -----------------------------------------------------------------------
    # Panel b: 1D Along-stream chainage comparison (0 to 6.1 km)
    # -----------------------------------------------------------------------
    ax_b = fig.add_axes([0.585, 0.722, 0.395, 0.215])
    # Shaded unmonitored upstream blind zone for Coverage + route at n=10 (2.35 to 5.90 km fold-0 farthest held-out target)
    ax_b.add_patch(Rectangle((2.35, 0.62), 3.55, 0.76, facecolor=NPG["navy_pale"], edgecolor=NPG["periwinkle"], lw=0.6, ls="--", zorder=0))
    ax_b.text(
        4.125,
        1.00,
        "Unmonitored upstream blind zone\nunder coverage + route at n = 10",
        ha="center",
        va="center",
        fontsize=6.0,
        color=NPG["navy_dark"],
        style="italic",
        zorder=2,
    )

    for y_row, df_r, col, mk, sz, label_r in [
        (2.0, sel_p, METHOD_COL[P], "o", 32, "Max 5.75 km\n(100% support)"),
        (1.0, sel_b, METHOD_COL[B], "s", 28, "Max 2.35 km"),
        (0.0, held, "#64748B", "|", 46, ""),
    ]:
        km = df_r["chainage_m"].to_numpy(float) / 1000.0
        ax_b.hlines(y_row, 0, 6.10, colors="#CBD5E1", lw=0.8, zorder=1)
        kw_sc = dict(marker=mk, s=sz, c=col, zorder=4)
        if mk != "|":
            kw_sc["edgecolors"] = "white"
            kw_sc["linewidths"] = 0.4
        else:
            kw_sc["linewidths"] = 1.25
        ax_b.scatter(km, np.full(len(km), y_row), **kw_sc)
        if y_row == 2.0:
            ax_b.text(5.75, 2.27, "5.75 km (route proxy 11.50 km)", ha="right", va="bottom", fontsize=6.1, fontweight="semibold", color=col)
        elif y_row == 1.0:
            ax_b.text(2.35, 1.27, "2.35 km (proxy 4.70 km)", ha="center", va="bottom", fontsize=6.1, fontweight="semibold", color=col)

    ax_b.set_xlim(-0.15, 6.20)
    ax_b.set_ylim(-0.45, 2.75)
    ax_b.set_xticks(range(7))
    ax_b.set_yticks([0, 1, 2])
    ax_b.set_yticklabels(["Held-out\nstations (20)", "Coverage\n+ route (10)", "Information\nrule (10)"], fontsize=6.7, color="#0F172A")
    ax_b.tick_params(axis="y", length=0, pad=4)
    ax_b.spines["left"].set_visible(False)
    ax_b.set_xlabel("Distance upstream from common origin (km)", fontsize=7.1)
    ax_b.set_title("Along-stream placement (2015-09-01, fold 0, n = 10)", loc="left", pad=5, fontsize=7.5, color="#0F172A")
    figure_panel_tag(fig, 0.495, 0.968, "b")

    # -----------------------------------------------------------------------
    # Panel c: Four-ion standardized MSE across 6 methods (n = 10, 20, 30)
    # -----------------------------------------------------------------------
    ax_c = fig.add_axes([0.088, 0.398, 0.382, 0.215])
    ax_c.axvspan(8.2, 12.2, color=NPG["coral_pale"], alpha=0.95, zorder=0)
    ax_c.text(10.5, 0.525, "Sparse regime", ha="center", va="top", fontsize=6.0, fontweight="semibold", color=NPG["coral_dark"])

    for m in [RAND, MAXIMIN, POINT, GAIN, B, P]:
        qm = overall.loc[overall.method.eq(m)].sort_values("n_sampled")
        lw = 1.75 if m in (P, B) else 1.05
        ms = 4.2 if m in (P, B) else 3.4
        ax_c.plot(
            qm["n_sampled"],
            qm["standardized_mse"],
            color=METHOD_COL[m],
            marker=METHOD_MARKER[m],
            ms=ms,
            mec="white",
            mew=0.4,
            lw=lw,
            zorder=5 if m == P else 3,
            label=METHOD_SHORT[m],
        )

    # Clear sparse-regime callout at n=10
    y_b10 = float(overall.loc[overall.method.eq(B) & overall.n_sampled.eq(10), "standardized_mse"].iloc[0])
    y_p10 = float(overall.loc[overall.method.eq(P) & overall.n_sampled.eq(10), "standardized_mse"].iloc[0])
    ax_c.annotate(
        "",
        xy=(11.1, y_p10 + 0.012),
        xytext=(11.1, y_b10 - 0.012),
        arrowprops={"arrowstyle": "<->", "color": NPG["coral_dark"], "lw": 0.85},
        zorder=6,
    )
    ax_c.text(
        12.0,
        0.31,
        "−75.8% vs coverage\n−49.0% vs random",
        fontsize=6.3,
        fontweight="semibold",
        color=NPG["coral_dark"],
        va="center",
        bbox={"facecolor": "white", "edgecolor": NPG["salmon"], "lw": 0.5, "alpha": 0.94, "pad": 1.6},
    )

    ax_c.set_xlim(8.0, 32.0)
    ax_c.set_ylim(0.04, 0.545)
    ax_c.set_xticks([10, 20, 30])
    ax_c.set_xlabel("New samples per fold (n)", fontsize=7.1)
    ax_c.set_ylabel("Standardized MSE (4 ions)", fontsize=7.1)
    ax_c.set_title("Held-out chemical prediction error", loc="left", pad=5, fontsize=7.6, color="#0F172A")
    figure_panel_tag(fig, 0.012, 0.642, "c")

    # -----------------------------------------------------------------------
    # Panel d: Campaign-specific MSE reduction vs Coverage + route (Unified Teal-Brown!)
    # -----------------------------------------------------------------------
    ax_d = fig.add_axes([0.575, 0.398, 0.330, 0.215])
    q_mat = by_ci.groupby(["date", "method", "n_sampled"])["standardized_mse"].mean().unstack("method")
    mat = (100.0 * (1.0 - q_mat[P] / q_mat[B])).unstack("n_sampled")
    im_d = annotated_matrix(
        ax_d,
        mat.to_numpy(float),
        ["10", "20", "30"],
        [str(d) for d in mat.index],
        cmap=DIV_NPG,
        vmin=-90.0,
        vmax=90.0,
        fmt="+.1f",
        fontsize=6.5,
    )
    ax_d.set_xlabel("New samples per fold (n)", fontsize=7.1)
    ax_d.set_title("Campaign MSE reduction vs coverage (%)", loc="left", pad=5, fontsize=7.6, color="#0F172A")
    figure_panel_tag(fig, 0.495, 0.642, "d")

    cax_d = fig.add_axes([0.916, 0.398, 0.015, 0.215])
    cb_d = fig.colorbar(im_d, cax=cax_d, ticks=[-80, -40, 0, 40, 80])
    cb_d.ax.tick_params(labelsize=6.1, length=2, pad=1.5)
    cb_d.outline.set_linewidth(0.45)
    cb_d.set_label("+ favors Info rule (%)", fontsize=6.4, labelpad=2)

    # -----------------------------------------------------------------------
    # Panel e: Reach support retained (%) with 90% feasibility zone
    # -----------------------------------------------------------------------
    ax_e = fig.add_axes([0.088, 0.125, 0.382, 0.190])
    ax_e.axhspan(90.0, 108.0, color=NPG["teal_pale"], alpha=0.88, zorder=0)
    ax_e.axhline(90.0, color=NPG["teal_dark"], lw=0.7, ls=":", zorder=1)
    ax_e.axhline(100.0, color=NPG["slate"], lw=0.6, ls="--", zorder=1)

    for m in [RAND, MAXIMIN, POINT, GAIN, B, P]:
        qm = supp.loc[supp.method.eq(m)].sort_values("n_sampled")
        lw = 1.7 if m in (P, B) else 1.05
        ms = 4.0 if m in (P, B) else 3.2
        ax_e.plot(
            qm["n_sampled"],
            100.0 * qm["support_ratio"],
            color=METHOD_COL[m],
            marker=METHOD_MARKER[m],
            ms=ms,
            mec="white",
            mew=0.4,
            lw=lw,
            zorder=5 if m == P else 3,
        )
    ax_e.text(20.0, 86.2, "90% feasibility threshold (Info rule: 60/60 met)", ha="center", va="top", fontsize=6.0, color=NPG["teal_dark"])
    ax_e.set_xlim(8.0, 32.0)
    ax_e.set_ylim(68, 107)
    ax_e.set_xticks([10, 20, 30])
    ax_e.set_xlabel("New samples per fold (n)", fontsize=7.1)
    ax_e.set_ylabel("Support vs coverage (%)", fontsize=7.1)
    ax_e.set_title("Along-stream support retained", loc="left", pad=5, fontsize=7.6, color="#0F172A")
    figure_panel_tag(fig, 0.012, 0.342, "e")

    # -----------------------------------------------------------------------
    # Panel f: Along-reach closed travel proxy (km)
    # -----------------------------------------------------------------------
    ax_f = fig.add_axes([0.575, 0.125, 0.382, 0.190])
    for m in [RAND, MAXIMIN, POINT, GAIN, B, P]:
        qm = supp.loc[supp.method.eq(m)].sort_values("n_sampled")
        lw = 1.7 if m in (P, B) else 1.05
        ms = 4.0 if m in (P, B) else 3.2
        ax_f.plot(
            qm["n_sampled"],
            qm["route_proxy_km"],
            color=METHOD_COL[m],
            marker=METHOD_MARKER[m],
            ms=ms,
            mec="white",
            mew=0.4,
            lw=lw,
            zorder=5 if m == P else 3,
        )
    ax_f.annotate(
        "Coverage clustered\ndownstream (4.7 km)",
        xy=(10.0, 4.72),
        xytext=(15.0, 6.0),
        fontsize=6.0,
        color=METHOD_COL[B],
        arrowprops={"arrowstyle": "->", "color": METHOD_COL[B], "lw": 0.6},
    )
    ax_f.text(25.0, 10.6, "Converges (~11.8 km)\nas density rises", ha="center", va="top", fontsize=6.0, color="#475569")
    ax_f.set_xlim(8.0, 32.0)
    ax_f.set_ylim(3.8, 13.0)
    ax_f.set_xticks([10, 20, 30])
    ax_f.set_xlabel("New samples per fold (n)", fontsize=7.1)
    ax_f.set_ylabel("Closed reach distance (km)", fontsize=7.1)
    ax_f.set_title("Along-stream travel proxy", loc="left", pad=5, fontsize=7.6, color="#0F172A")
    figure_panel_tag(fig, 0.495, 0.342, "f")

    # Shared 6-method bottom legend
    leg_h = [
        Line2D(
            [0],
            [0],
            color=METHOD_COL[m],
            marker=METHOD_MARKER[m],
            ms=4.3,
            mec="white",
            mew=0.35,
            lw=1.45 if m in (P, B) else 1.1,
            label=METHOD_SHORT[m],
        )
        for m in EXT_ORDER
    ]
    fig.legend(
        handles=leg_h,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.012),
        ncol=3,
        fontsize=6.7,
        columnspacing=1.35,
        labelspacing=0.3,
        handlelength=1.6,
    )

    return export_figure(
        fig,
        OUT_MAIN,
        "Figure_4",
        meta={
            "description": "Independent Dead Run urban-stream validation linking real 2D/1D station spread with sparse-sampling MSE gains and resource convergence.",
            "sources": [
                "04_派生绘图数据_Derived_Data/deadrun_station_tracks_fold0.csv",
                "ExternalValidation/overall_metrics.csv",
                "ExternalValidation/results_by_campaign_ion.csv",
                "ExternalValidation/support_comparisons.csv",
            ],
        },
    )


if __name__ == "__main__":
    build_fig4()
