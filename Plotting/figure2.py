"""Figure 2: Equal-sample trade-offs, coverage-feasibility frontier, and aligned equal-cost decision metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from nc_style import (
    B,
    DOUBLE_COL_IN,
    GAIN,
    INFO_ONLY,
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
    apply_nc_rcparams,
    export_figure,
    figure_panel_tag,
)


def build_fig2() -> dict:
    apply_nc_rcparams()

    curves = pd.read_csv(PLOT_DATA_DIR / "RevisionValidation/pointwise_curves.csv")
    equal = pd.read_csv(PLOT_DATA_DIR / "RevisionValidation/equal_cost.csv")
    eq500 = equal.loc[equal.sample_cost_cny.eq(500)].copy()

    # Merge equal-cost designs against paired coverage baseline
    base_eq = eq500.loc[
        eq500.method.eq(B),
        ["bank", "candidate_pool_size", "reference_n", "integrated_variance", "coverage_weight", "route_proxy_km"],
    ]
    eq_m = eq500.merge(base_eq, on=["bank", "candidate_pool_size", "reference_n"], suffixes=("", "_base"))
    eq_m["j_red_pct"] = 100.0 * (1.0 - eq_m["integrated_variance"] / eq_m["integrated_variance_base"])
    eq_m["f_ret_pct"] = 100.0 * (eq_m["coverage_weight"] / eq_m["coverage_weight_base"])
    eq_m["route_ratio"] = eq_m["route_proxy_km"] / eq_m["route_proxy_km_base"]

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 152.0 * MM_TO_IN))

    # -----------------------------------------------------------------------
    # Panel a: Equal-sample-size trade-off (12 large-scale designs)
    # -----------------------------------------------------------------------
    ax_a = fig.add_axes([0.085, 0.595, 0.355, 0.315])
    keys = ["bank", "candidate_pool_size", "n_sampled"]
    sel = curves.loc[
        curves.candidate_pool_size.isin([8000, 16000])
        & curves.n_sampled.isin([200, 400])
        & curves.method.isin([P, B])
    ]
    pr = sel.loc[sel.method.eq(P)].drop(columns="method")
    ba = sel.loc[sel.method.eq(B)].drop(columns="method")
    t = pr.merge(ba, on=keys, suffixes=("_p", "_b"))
    t["route_inc_pct"] = 100.0 * (t["route_proxy_km_p"] / t["route_proxy_km_b"] - 1.0)
    t["var_red_pct"] = 100.0 * (1.0 - t["normalized_variance_p"] / t["normalized_variance_b"])

    ax_a.axvline(0, color="#CBD5E1", lw=0.6, ls="--", zorder=0)
    ax_a.axhline(0, color="#CBD5E1", lw=0.6, ls="--", zorder=0)

    # Mean crosshair
    mx, my = t["route_inc_pct"].mean(), t["var_red_pct"].mean()
    ax_a.axvline(mx, color=NPG["coral"], lw=0.65, ls=":", alpha=0.65, zorder=1)
    ax_a.axhline(my, color=NPG["coral"], lw=0.65, ls=":", alpha=0.65, zorder=1)

    for (k, n_pool), col, mk, filled in [
        ((200, 8000), NPG["coral"], "o", False),
        ((200, 16000), NPG["coral"], "o", True),
        ((400, 8000), NPG["navy"], "s", False),
        ((400, 16000), NPG["navy"], "s", True),
    ]:
        q = t.loc[t.n_sampled.eq(k) & t.candidate_pool_size.eq(n_pool)]
        ax_a.scatter(
            q["route_inc_pct"],
            q["var_red_pct"],
            s=36,
            marker=mk,
            facecolors=col if filled else "white",
            edgecolors=col,
            linewidths=1.05 if not filled else 0.5,
            zorder=4,
            label=f"k = {k}, N = {n_pool // 1000}k",
        )

    ax_a.scatter([mx], [my], s=48, marker="D", c="#0F172A", edgecolors="white", lw=0.6, zorder=5)
    ax_a.annotate(
        f"12-design mean\n(+{my:.1f}% ΔJ, +{mx:.1f}% route)",
        xy=(mx, my),
        xytext=(0.8, 35.8),
        fontsize=6.3,
        fontweight="semibold",
        color="#0F172A",
        arrowprops={"arrowstyle": "->", "color": "#0F172A", "lw": 0.65, "connectionstyle": "arc3,rad=-0.12"},
        zorder=6,
    )
    ax_a.set_xlim(-3.5, 40.5)
    ax_a.set_ylim(0, 42)
    ax_a.set_xlabel("Route-proxy increase vs coverage (%)", fontsize=7.2)
    ax_a.set_ylabel("Variance reduction vs coverage (%)", fontsize=7.2)
    ax_a.set_title("Equal-sample trade-off (12 large designs)", loc="left", pad=5, fontsize=7.8, color="#0F172A")
    ax_a.legend(loc="lower right", fontsize=6.3, handletextpad=0.3, labelspacing=0.28)
    figure_panel_tag(fig, 0.015, 0.946, "a")

    # -----------------------------------------------------------------------
    # Panel b: Equal-cost Coverage-Feasibility Frontier (Broken X-Axis!)
    # Left slice: 0-14% support (Information + route infeasible collapse)
    # Right slice: 95.5-101.2% support (Feasible coverage-constrained frontier)
    # -----------------------------------------------------------------------
    ax_bL = fig.add_axes([0.545, 0.595, 0.112, 0.315])
    ax_bR = fig.add_axes([0.675, 0.595, 0.295, 0.315], sharey=ax_bL)

    # Shaded feasibility regimes (strictly NPG pale tints)
    ax_bL.axvspan(0, 14, color=NPG["umber_pale"], alpha=0.95, zorder=0)
    ax_bR.axvspan(95.5, 101.3, color=NPG["teal_pale"], alpha=0.80, zorder=0)
    ax_bR.axvline(100.0, color=NPG["slate"], lw=0.65, ls="--", zorder=1)
    ax_bR.axhline(0.0, color=NPG["slate"], lw=0.65, ls="--", zorder=1)
    ax_bL.axhline(0.0, color=NPG["slate"], lw=0.65, ls="--", zorder=1)

    # Plot Information + route (no coverage) on left broken slice
    q_io = eq_m.loc[eq_m.method.eq(INFO_ONLY)]
    ax_bL.scatter(
        q_io["f_ret_pct"],
        q_io["j_red_pct"],
        s=18,
        marker=METHOD_MARKER[INFO_ONLY],
        c=METHOD_COL[INFO_ONLY],
        alpha=0.55,
        edgecolors="white",
        lw=0.3,
        zorder=3,
    )
    ax_bL.scatter(
        [q_io["f_ret_pct"].mean()],
        [q_io["j_red_pct"].mean()],
        s=52,
        marker="D",
        c=METHOD_COL[INFO_ONLY],
        edgecolors="white",
        lw=0.8,
        zorder=5,
    )
    ax_bL.text(
        7.0,
        24.0,
        "No coverage\nconstraint\n(mean 6.0%\nsupport;\n0/18 feasible)",
        ha="center",
        va="center",
        fontsize=6.0,
        color=NPG["umber"],
        fontweight="semibold",
    )
    ax_bL.annotate(
        "",
        xy=(q_io["f_ret_pct"].mean(), q_io["j_red_pct"].mean() - 2.0),
        xytext=(7.0, 32.5),
        arrowprops={"arrowstyle": "->", "color": NPG["umber"], "lw": 0.65},
    )

    # Plot 4 coverage-constrained rules on right feasible slice
    for m in [B, POINT, GAIN, P]:
        qm = eq_m.loc[eq_m.method.eq(m)]
        ax_bR.scatter(
            qm["f_ret_pct"],
            qm["j_red_pct"],
            s=19 if m != B else 26,
            marker=METHOD_MARKER[m],
            c=METHOD_COL[m],
            alpha=0.42 if m != B else 0.9,
            edgecolors="white",
            lw=0.3,
            zorder=3,
        )
        mx_m, my_m = qm["f_ret_pct"].mean(), qm["j_red_pct"].mean()
        ax_bR.scatter(
            [mx_m],
            [my_m],
            s=54,
            marker="D",
            c=METHOD_COL[m],
            edgecolors="white",
            lw=0.85,
            zorder=6,
        )

    # Clean non-overlapping callouts for means in right slice
    ax_bR.text(98.4, 51.0, "Feasible breadth zone (≥95% support)", fontsize=6.3, fontweight="semibold", color=NPG["teal_dark"], ha="center", va="top")
    ax_bR.annotate(
        "Info rule\n(99.4%, +20.4%)",
        xy=(99.43, 20.37),
        xytext=(96.3, 12.0),
        fontsize=6.1,
        fontweight="semibold",
        color=METHOD_COL[P],
        arrowprops={"arrowstyle": "->", "color": METHOD_COL[P], "lw": 0.6},
        zorder=7,
    )
    ax_bR.annotate(
        "Gain/cost (99.0%, +22.5%)",
        xy=(98.97, 22.46),
        xytext=(95.8, 39.0),
        fontsize=6.0,
        color=METHOD_COL[GAIN],
        arrowprops={"arrowstyle": "->", "color": METHOD_COL[GAIN], "lw": 0.55},
        zorder=7,
    )
    ax_bR.annotate(
        "Baseline\n(100%, 0%)",
        xy=(100.0, 0.0),
        xytext=(97.4, 3.0),
        fontsize=6.0,
        color=METHOD_COL[B],
        arrowprops={"arrowstyle": "->", "color": METHOD_COL[B], "lw": 0.55},
        zorder=7,
    )

    ax_bL.set_xlim(0, 14)
    ax_bR.set_xlim(95.5, 101.2)
    ax_bL.set_ylim(-4, 56)
    ax_bL.set_xticks([0, 6, 12])
    ax_bR.set_xticks([96, 98, 100])
    ax_bL.set_ylabel("Equal-cost ΔJ vs coverage (%)", fontsize=7.2)
    ax_bR.spines["left"].set_visible(False)
    ax_bR.tick_params(axis="y", left=False, labelleft=False)
    ax_bL.spines["right"].set_visible(False)

    # Diagonal break marks //
    d = 0.018
    kw_brk = dict(color="#475569", lw=0.75, clip_on=False)
    ax_bL.plot((1 - d * 2.5, 1 + d * 2.5), (-d, +d), transform=ax_bL.transAxes, **kw_brk)
    ax_bR.plot((-d, +d), (-d, +d), transform=ax_bR.transAxes, **kw_brk)

    fig.text(0.755, 0.543, r"Weighted survey support retained $F / F_{\mathrm{base}}$ (%)", ha="center", fontsize=7.2, color="#1E293B")
    ax_bL.set_title("Equal-cost feasibility frontier (18 designs, CNY 500/site)", loc="left", pad=5, fontsize=7.8, color="#0F172A")
    figure_panel_tag(fig, 0.482, 0.946, "b")

    # -----------------------------------------------------------------------
    # Bottom row (c, d, e): Three aligned equal-cost metric columns (shared method rows)
    # -----------------------------------------------------------------------
    row_methods = [P, GAIN, POINT, B]  # top to bottom
    y_pos = {m: 3 - i for i, m in enumerate(row_methods)}
    row_labels = [
        "Information rule\n(proposed)",
        "Gain/cost\n+ route",
        "Pointwise variance\n+ route",
        "Coverage + route\n(baseline)",
    ]

    bot_y = 0.115
    bot_h = 0.315
    col_specs = [
        ("c", [0.195, bot_y, 0.235, bot_h], "j_red_pct", "Variance reduction ΔJ (%)", 0.0, (-3, 53), "{:+.1f}%", 0.145),
        ("d", [0.470, bot_y, 0.235, bot_h], "f_ret_pct", r"Support retained $F / F_{\mathrm{base}}$ (%)", 100.0, (96.5, 102.9), "{:.1f}%", 0.445),
        ("e", [0.745, bot_y, 0.235, bot_h], "route_ratio", r"Route-proxy ratio $L / L_{\mathrm{base}}$ (×)", 1.0, (0.94, 1.62), "{:.2f}×", 0.720),
    ]

    rng = np.random.default_rng(42)
    # Deterministic y-offsets for the 18 designs (3 budgets × 2 pools × 3 banks)
    budget_shift = {100: -0.17, 200: 0.0, 300: 0.17}

    for letter, rect, col_name, xlabel, ref_val, xlim, fmt_str, tag_x in col_specs:
        ax = fig.add_axes(rect)
        # Subtle alternating horizontal row bands
        for r_i in range(4):
            if r_i % 2 == 0:
                ax.axhspan(r_i - 0.42, r_i + 0.42, color="#F8FAFC", zorder=0)
        ax.axvline(ref_val, color="#475569", lw=0.75, ls="--", zorder=1)
        if letter == "d":
            ax.axvline(95.0, color="#94A3B8", lw=0.55, ls=":", zorder=1)

        for m in row_methods:
            yc = y_pos[m]
            qm = eq_m.loc[eq_m.method.eq(m)]
            vals = qm[col_name].to_numpy(float)
            vmin, vmax, vmean = vals.min(), vals.max(), vals.mean()

            # Horizontal min-max whisker bar
            if m != B:
                ax.plot([vmin, vmax], [yc, yc], color=METHOD_COL[m], lw=1.4, alpha=0.45, zorder=2)
                for _, row in qm.iterrows():
                    mk = "o" if row["candidate_pool_size"] == 8000 else "s"
                    y_jit = yc + budget_shift[int(row["reference_n"])] + rng.uniform(-0.045, 0.045)
                    ax.scatter(
                        row[col_name],
                        y_jit,
                        s=16,
                        marker=mk,
                        c=METHOD_COL[m],
                        alpha=0.58,
                        edgecolors="white",
                        lw=0.25,
                        zorder=3,
                    )
            # Bold mean diamond
            ax.scatter(
                [vmean],
                [yc],
                s=46,
                marker="D",
                c=METHOD_COL[m],
                edgecolors="white",
                lw=0.85,
                zorder=5,
            )
            # Right-aligned numeric mean readout (pinned cleanly at right edge of axis)
            x_txt = xlim[1] - 0.02 * (xlim[1] - xlim[0])
            ax.text(
                x_txt,
                yc,
                fmt_str.format(vmean),
                ha="right",
                va="center",
                fontsize=6.8,
                fontweight="bold" if m == P else "semibold",
                color=METHOD_COL[m],
                zorder=6,
            )

        ax.set_xlim(*xlim)
        ax.set_ylim(-0.55, 3.55)
        ax.set_yticks([3, 2, 1, 0])
        if letter == "c":
            ax.set_yticklabels(row_labels, fontsize=6.9, color="#0F172A")
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
        ax.set_xlabel(xlabel, fontsize=7.1)
        titles_bot = {
            "c": "Regional variance gain",
            "d": "Weighted support retained",
            "e": "Travel effort ratio",
        }
        ax.set_title(titles_bot[letter], loc="left", pad=5, fontsize=7.6, color="#0F172A")
        figure_panel_tag(fig, tag_x, 0.466, letter)

    # Bottom legend for c-e encodings
    enc_handles = [
        Line2D([0], [0], marker="o", ls="none", ms=4.2, mfc=NPG["slate"], mec="white", label="N = 8,000 design"),
        Line2D([0], [0], marker="s", ls="none", ms=4.2, mfc=NPG["slate"], mec="white", label="N = 16,000 design"),
        Line2D([0], [0], marker="D", ls="none", ms=5.0, mfc=NPG["coral"], mec="white", label="18-design mean"),
        Line2D([0], [0], color=NPG["slate"], lw=1.4, alpha=0.5, label="Min–max across 18 designs (3 banks × 2 pools × 3 budgets)"),
    ]
    fig.legend(
        handles=enc_handles,
        loc="lower center",
        bbox_to_anchor=(0.55, 0.012),
        ncol=4,
        fontsize=6.4,
        columnspacing=0.95,
        handlelength=1.2,
        handletextpad=0.3,
    )

    return export_figure(
        fig,
        OUT_MAIN,
        "Figure_2",
        meta={
            "description": "Equal-sample trade-offs, equal-cost coverage feasibility frontier (including unconstrained collapse), and aligned equal-cost decision metrics.",
            "sources": [
                "RevisionValidation/pointwise_curves.csv",
                "RevisionValidation/equal_cost.csv",
                "RevisionValidation/equal_cost_method_summary.csv",
            ],
        },
    )


if __name__ == "__main__":
    build_fig2()
