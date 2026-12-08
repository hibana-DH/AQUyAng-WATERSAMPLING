"""Upgraded priority Supplementary Figures (S1, S11, S12, S13, S15, S16) aligned with NC Main Figures."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from PIL import Image

from nc_style import (
    B,
    COHORT_COL,
    DIV_NPG,
    DOUBLE_COL_IN,
    GAIN,
    METHOD_COL,
    METHOD_MARKER,
    METHOD_SHORT,
    MM_TO_IN,
    NPG,
    OUT_SUPP,
    P,
    PLOT_DATA_DIR,
    POINT,
    RAND,
    RULES_4,
    STRAT,
    annotated_matrix,
    apply_nc_rcparams,
    draw_chengdu_water,
    export_figure,
    figure_panel_tag,
    style_chengdu_map,
)


def build_s1() -> dict:
    apply_nc_rcparams()
    mst = pd.read_csv(PLOT_DATA_DIR / "OriginalProcessed/unified_site_year_master.csv")
    pts = pd.read_csv(PLOT_DATA_DIR / "OriginalProcessed/point_planning_scores.csv")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 152.0 * MM_TO_IN))

    # a: Field sampling photo
    ax_a = fig.add_axes([0.065, 0.575, 0.390, 0.340])
    ax_a.imshow(Image.open(PLOT_DATA_DIR / "SourceData/field_sampling.png"))
    ax_a.axis("off")
    ax_a.set_title("Chengdu urban-water field sampling", loc="left", pad=5, fontsize=7.6, color="#0F172A")
    figure_panel_tag(fig, 0.015, 0.950, "a")

    # b: Chemical coverage of 245 historical sites (harmonized cohort palette!)
    ax_b = fig.add_axes([0.535, 0.605, 0.435, 0.285])
    draw_chengdu_water(ax_b, color="#94A3B8", lw=0.22, alpha=0.6, zorder=1)
    piv = mst.pivot(index="spatial_point_id", columns="sampling_year", values="chemical_observed").fillna(0)
    uniq = mst.drop_duplicates("spatial_point_id").set_index("spatial_point_id").loc[piv.index]
    for key, mask, lab, sz in [
        ("unobs", piv[2023].eq(0) & piv[2024].eq(0), "Spatial only (115)", 10),
        ("y2023", piv[2023].eq(1) & piv[2024].eq(0), "2023 only (45)", 15),
        ("y2024", piv[2023].eq(0) & piv[2024].eq(1), "2024 only (43)", 15),
        ("both", piv[2023].eq(1) & piv[2024].eq(1), "Both years (42)", 18),
    ]:
        sub = uniq.loc[mask]
        ax_b.scatter(sub["longitude"], sub["latitude"], s=sz, c=COHORT_COL[key], edgecolors="white", lw=0.3, label=lab, zorder=3)
    style_chengdu_map(ax_b)
    ax_b.legend(loc="upper left", fontsize=6.2, handletextpad=0.25, labelspacing=0.25, frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.9)
    ax_b.set_title("Chemical availability across 245 sites", loc="left", pad=5, fontsize=7.6, color="#0F172A")
    figure_panel_tag(fig, 0.480, 0.950, "b")

    # c: 2023 Spatial vs chemical contrast
    ax_c = fig.add_axes([0.085, 0.115, 0.355, 0.335])
    sub23 = pts.loc[pts.sampling_year.eq(2023)]
    ok23 = sub23.chemical_observed.eq(1)
    ax_c.axhline(0, color="#CBD5E1", lw=0.5, ls="--", zorder=0)
    ax_c.axvline(0, color="#CBD5E1", lw=0.5, ls="--", zorder=0)
    ax_c.scatter(sub23.loc[~ok23, "drainage_demand_score"], sub23.loc[~ok23, "visible_blue_capacity_score"], c="#CBD5E1", s=10, alpha=0.65, lw=0)
    sc = ax_c.scatter(
        sub23.loc[ok23, "drainage_demand_score"],
        sub23.loc[ok23, "visible_blue_capacity_score"],
        c=sub23.loc[ok23, "chemical_signal_residual"],
        cmap=DIV_NPG,
        vmin=-2,
        vmax=2,
        s=20,
        edgecolors="white",
        lw=0.35,
        zorder=3,
    )
    cax = fig.add_axes([0.450, 0.115, 0.015, 0.335])
    cb = fig.colorbar(sc, cax=cax, ticks=[-2, -1, 0, 1, 2])
    cb.ax.tick_params(labelsize=6.2)
    cb.outline.set_linewidth(0.45)
    cb.set_label("Chemical residual R (2023)", fontsize=6.6)
    ax_c.set_xlabel("Drainage-demand proxy D (unitless)", fontsize=7.1)
    ax_c.set_ylabel("Visible-capacity proxy K (unitless)", fontsize=7.1)
    ax_c.set_title("Spatial vs chemical contrast (2023, n = 87)", loc="left", pad=5, fontsize=7.6, color="#0F172A")
    figure_panel_tag(fig, 0.015, 0.482, "c")

    # d: Harmonized 4-step selection flowchart matching Graphical Abstract
    ax_d = fig.add_axes([0.555, 0.105, 0.415, 0.350])
    ax_d.set_xlim(0, 1)
    ax_d.set_ylim(0, 1)
    ax_d.axis("off")
    steps = [
        ("1. Coverage gate", "Retain candidates with ΔF ≥ 90% of step max", NPG["teal"]),
        ("2. Regional information", "Shortlist top-3 expected ΔJ across 1,000 targets", NPG["coral"]),
        ("3. Route insertion", "Select minimum closed-tour distance increment ΔL", NPG["navy"]),
        ("4. Posterior update", "Update support union & GP conditional covariance", NPG["slate"]),
    ]
    for i, (head, desc, col) in enumerate(steps):
        y = 0.78 - i * 0.24
        ax_d.add_patch(FancyBboxPatch((0.04, y), 0.92, 0.175, boxstyle="round,pad=0.0,rounding_size=0.025", fc="white", ec=col, lw=0.95))
        ax_d.text(0.08, y + 0.118, head, ha="left", va="center", fontsize=7.3, fontweight="bold", color=col)
        ax_d.text(0.08, y + 0.050, desc, ha="left", va="center", fontsize=6.4, color="#334155")
        if i < 3:
            ax_d.annotate("", xy=(0.50, y - 0.062), xytext=(0.50, y - 0.005), arrowprops={"arrowstyle": "-|>", "lw": 0.9, "color": "#475569"})
    ax_d.set_title("Sequential coverage–information–route rule", loc="left", pad=5, fontsize=7.6, color="#0F172A")
    figure_panel_tag(fig, 0.510, 0.482, "d")

    return export_figure(fig, OUT_SUPP, "Supplementary_Figure_1")


def build_s11() -> dict:
    apply_nc_rcparams()
    mb = pd.read_csv(PLOT_DATA_DIR / "UQResults/model_by_bank.csv")
    syn = pd.read_csv(PLOT_DATA_DIR / "UQResults/synthetic_comparisons.csv")
    sub16 = mb.loc[mb.candidate_pool_size.eq(16000) & mb.method.isin([P, B])]

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 148.0 * MM_TO_IN))
    ax_a = fig.add_axes([0.090, 0.585, 0.375, 0.320])
    ax_b = fig.add_axes([0.575, 0.585, 0.385, 0.320])
    ax_c = fig.add_axes([0.090, 0.130, 0.375, 0.310])
    ax_d = fig.add_axes([0.575, 0.130, 0.385, 0.310])

    # a & b: Individual 3-bank thin lines + bold 3-bank mean
    for ax, col_y, yl, title, letter, tx in [
        (ax_a, "normalized_variance", r"Remaining variance $J / J_0$", "Bank-level variance (N = 16,000)", "a", 0.015),
        (ax_b, "coverage_weight", "Weighted survey support F", "Bank-level support (N = 16,000)", "b", 0.495),
    ]:
        for m in [B, P]:
            qm = sub16.loc[sub16.method.eq(m)]
            for _, g in qm.groupby("bank"):
                g = g.sort_values("budget")
                ax.plot(g["budget"], g[col_y], color=METHOD_COL[m], lw=0.7, alpha=0.35, ls="-")
            mn = qm.groupby("budget", as_index=False)[col_y].mean().sort_values("budget")
            ax.plot(mn["budget"], mn[col_y], "o-", color=METHOD_COL[m], lw=1.7, ms=3.8, mec="white", mew=0.4, label=METHOD_SHORT[m])
        ax.set_xlabel("Sample budget k (sites)", fontsize=7.1)
        ax.set_ylabel(yl, fontsize=7.1)
        ax.set_title(title, loc="left", pad=5, fontsize=7.6, color="#0F172A")
        figure_panel_tag(fig, tx, 0.945, letter)
    ax_a.legend(loc="upper right", fontsize=6.5)

    # c: Monte Carlo 95% interval widths across 90 paired Gaussian cases (percentage points)
    syn["width_pp"] = syn["simulated_reduction_MC95_high"] - syn["simulated_reduction_MC95_low"]
    ax_c.hist(syn["width_pp"], bins=18, color=NPG["coral"], alpha=0.84, edgecolor="white", lw=0.5)
    ax_c.axvline(syn["width_pp"].median(), color="#0F172A", lw=1.0, ls="--")
    ax_c.text(syn["width_pp"].median() + 0.15, ax_c.get_ylim()[1] * 0.88, f"Median = {syn['width_pp'].median():.2f} pp", fontsize=6.4, fontweight="semibold", color="#0F172A")
    ax_c.set_xlabel("95% MC interval width (percentage points)", fontsize=7.1)
    ax_c.set_ylabel("Number of paired cases (of 90)", fontsize=7.1)
    ax_c.set_title("MC precision (256 sims; 1,000 resamples)", loc="left", pad=5, fontsize=7.6, color="#0F172A")
    figure_panel_tag(fig, 0.015, 0.478, "c")

    # d: Simulation minus analytical deviation across 90 paired cases
    syn["dev_pp"] = syn["simulated_mse_reduction_pct"] - syn["expected_mse_reduction_pct"]
    ax_d.axhline(0.0, color="#475569", lw=0.8, ls="--", zorder=1)
    ax_d.scatter(syn["expected_mse_reduction_pct"], syn["dev_pp"], s=22, c=NPG["navy"], alpha=0.78, edgecolors="white", lw=0.35, zorder=3)
    ax_d.set_xlabel("Analytical expected MSE reduction (%)", fontsize=7.1)
    ax_d.set_ylabel("Simulated − analytical (pp)", fontsize=7.1)
    ax_d.set_title("Analytical vs finite-simulation agreement", loc="left", pad=5, fontsize=7.6, color="#0F172A")
    ax_d.text(0.97, 0.08, f"Mean bias = {syn['dev_pp'].mean():+.2f} pp", transform=ax_d.transAxes, ha="right", va="bottom", fontsize=6.4, color="#334155")
    figure_panel_tag(fig, 0.495, 0.478, "d")

    return export_figure(fig, OUT_SUPP, "Supplementary_Figure_11")


def build_s12() -> dict:
    apply_nc_rcparams()
    eq = pd.read_csv(PLOT_DATA_DIR / "ReplayAudit/historical_equal_count.csv")
    sm = pd.read_csv(PLOT_DATA_DIR / "ReplayAudit/historical_equal_count_summary.csv")
    methods = [P, B, RAND, STRAT]

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 152.0 * MM_TO_IN))
    ax_a = fig.add_axes([0.095, 0.595, 0.365, 0.310])
    ax_b = fig.add_axes([0.585, 0.595, 0.375, 0.310])
    ax_c = fig.add_axes([0.095, 0.145, 0.365, 0.310])
    ax_d = fig.add_axes([0.585, 0.145, 0.315, 0.310])

    for ax, metric, yl, title, letter, tx in [
        (ax_a, "mse", r"Held-out MSE ($C^2$ units)", "Composite chemical prediction error", "a", 0.015),
        (ax_b, "road_km", "Closed OSM road route (km)", "Directed road travel burden", "b", 0.498),
        (ax_c, "mae", "Held-out MAE (C units)", "Absolute chemical prediction error", "c", 0.015),
    ]:
        for m in methods:
            qm = sm.loc[sm.method.eq(m)].sort_values("budget_fraction")
            ax.plot(
                100 * qm["budget_fraction"],
                qm[metric],
                color=METHOD_COL[m],
                marker=METHOD_MARKER[m],
                ms=4.0,
                mec="white",
                mew=0.4,
                lw=1.6 if m in (P, B) else 1.1,
                label=METHOD_SHORT[m],
            )
        ax.set_xticks([10, 20, 30, 50])
        ax.set_xlabel("Sampled candidate pool (%)", fontsize=7.1)
        ax.set_ylabel(yl, fontsize=7.1)
        ax.set_title(title, loc="left", pad=5, fontsize=7.6, color="#0F172A")
        figure_panel_tag(fig, tx, 0.942 if letter in ("a", "b") else 0.488, letter)

    # Panel d: FIXED UNIFIED Teal-Brown diverging scale (+ favors Information rule = Teal!)
    q = eq.loc[eq.method.isin([P, B])].groupby(["heldout_block", "budget_fraction", "method"])["mse"].mean().unstack("method")
    mat = (100.0 * (1.0 - q[P] / q[B])).unstack("budget_fraction")
    im_d = annotated_matrix(
        ax_d,
        mat.to_numpy(float),
        ["10", "20", "30", "50"],
        [f"Block {int(i)}" for i in mat.index],
        cmap=DIV_NPG,
        vmin=-30.0,
        vmax=30.0,
        fmt="+.1f",
        fontsize=6.3,
    )
    ax_d.set_xlabel("Sampled candidate pool (%)", fontsize=7.1)
    ax_d.set_title("Block-level MSE reduction vs coverage (%)", loc="left", pad=5, fontsize=7.5, color="#0F172A")
    figure_panel_tag(fig, 0.498, 0.488, "d")

    cax_d = fig.add_axes([0.912, 0.145, 0.016, 0.310])
    cb_d = fig.colorbar(im_d, cax=cax_d, ticks=[-30, -15, 0, 15, 30])
    cb_d.ax.tick_params(labelsize=6.1)
    cb_d.outline.set_linewidth(0.45)
    cb_d.set_label("+ favors Info rule (%)", fontsize=6.4)

    leg_h = [
        Line2D([0], [0], color=METHOD_COL[m], marker=METHOD_MARKER[m], ms=4.2, mec="white", lw=1.4, label=METHOD_SHORT[m])
        for m in methods
    ]
    fig.legend(handles=leg_h, loc="lower center", bbox_to_anchor=(0.52, 0.015), ncol=4, fontsize=6.8, columnspacing=1.2)

    return export_figure(fig, OUT_SUPP, "Supplementary_Figure_12")


def build_s13() -> dict:
    apply_nc_rcparams()
    eq = pd.read_csv(PLOT_DATA_DIR / "RevisionValidation/equal_cost.csv")
    eq500 = eq.loc[eq.sample_cost_cny.eq(500) & eq.method.isin(RULES_4)]
    ecs = pd.read_csv(PLOT_DATA_DIR / "RevisionValidation/equal_cost_method_summary.csv").set_index("method")
    spo = pd.read_csv(PLOT_DATA_DIR / "RevisionValidation/source_process_overall.csv")
    spo = spo.loc[spo.endpoint.eq("mse")].copy()

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 156.0 * MM_TO_IN))
    ax_a = fig.add_axes([0.095, 0.600, 0.375, 0.310])
    ax_b = fig.add_axes([0.575, 0.600, 0.385, 0.310])
    ax_c = fig.add_axes([0.140, 0.140, 0.350, 0.305])
    ax_d = fig.add_axes([0.605, 0.140, 0.355, 0.305])

    # a: Cost frontier migrated cleanly from old Fig. 3b (3 banks x N=8k,16k)
    for m in [B, POINT, GAIN, P]:
        u = eq500.loc[eq500.method.eq(m)].groupby("reference_n", as_index=False).mean(numeric_only=True)
        ax_a.plot(
            u["budget_cny"] / 1000.0,
            u["integrated_variance"],
            color=METHOD_COL[m],
            marker=METHOD_MARKER[m],
            ms=4.0,
            mec="white",
            mew=0.4,
            lw=1.6 if m in (P, B) else 1.15,
            label=METHOD_SHORT[m],
        )
    ax_a.set_xlabel(r"Common cost ceiling ($10^3$ CNY)", fontsize=7.1)
    ax_a.set_ylabel(r"Integrated variance $J$ (std. resp.$^2$)", fontsize=7.1)
    ax_a.set_title("Equal-cost information frontier (CNY 500/site)", loc="left", pad=5, fontsize=7.5, color="#0F172A")
    ax_a.legend(loc="upper right", fontsize=6.1)
    figure_panel_tag(fig, 0.015, 0.946, "a")

    # b: 18-design min-max range for ΔJ and support across 3 non-baseline rules
    rules_3 = [P, GAIN, POINT]
    for i, m in enumerate(rules_3):
        r = ecs.loc[m]
        mn = r["mean_J_reduction_vs_coverage_pct"]
        lo = r["min_J_reduction_vs_coverage_pct"]
        hi = r["max_J_reduction_vs_coverage_pct"]
        ax_b.errorbar(i, mn, yerr=[[mn - lo], [hi - mn]], fmt="o", color=METHOD_COL[m], ecolor=METHOD_COL[m], ms=5.5, mec="white", capsize=3.5, lw=1.4)
        ax_b.text(i + 0.12, mn, f"{mn:.1f}%\n(F={r['mean_support_retained_pct']:.1f}%)", va="center", ha="left", fontsize=6.1, color=METHOD_COL[m], fontweight="semibold")
    ax_b.axhline(0, color="#64748B", lw=0.65, ls="--")
    ax_b.set_xlim(-0.4, 2.9)
    ax_b.set_ylim(-2, 42)
    ax_b.set_xticks([0, 1, 2])
    ax_b.set_xticklabels(["Information\nrule", "Gain/cost\n+ route", "Pointwise\nvariance"], fontsize=6.7)
    ax_b.set_ylabel("Equal-cost ΔJ vs coverage (%)", fontsize=7.1)
    ax_b.set_title("18-design mean and min–max range", loc="left", pad=5, fontsize=7.5, color="#0F172A")
    figure_panel_tag(fig, 0.498, 0.946, "b")

    # c & d: Complete 3-comparator source-field MSE (including Gain/cost + route!)
    scens = ["local_point_sources", "long_transport", "rainfall_triggered"]
    s_labs = ["Local\nsources", "Long\ntransport", "Rain\ntriggered"]
    for ax, comp_mode, title, letter, tx in [
        (ax_c, "equal_count", "Source-field MSE: equal samples (128 sims)", "c", 0.015),
        (ax_d, "equal_cost", "Source-field MSE: equal cost (128 sims)", "d", 0.515),
    ]:
        ax.axvline(0.0, color="#475569", lw=0.75, ls="--", zorder=1)
        for i, s in enumerate(scens):
            y0 = 2 - i
            for comp, dy, mk, col, lab in [
                (B, +0.20, "o", METHOD_COL[B], "vs Coverage + route"),
                (POINT, 0.0, "^", METHOD_COL[POINT], "vs Pointwise variance"),
                (GAIN, -0.20, "D", METHOD_COL[GAIN], "vs Gain/cost + route"),
            ]:
                sub = spo.loc[spo.scenario.eq(s) & spo.comparison.eq(comp_mode) & spo.comparator.eq(comp)]
                if comp_mode == "equal_cost":
                    sub = sub.loc[sub.sample_cost_cny.eq(500)]
                r = sub.iloc[0]
                ax.errorbar(
                    r.reduction_pct,
                    y0 + dy,
                    xerr=[[r.reduction_pct - r.mc95_low], [r.mc95_high - r.reduction_pct]],
                    fmt=mk,
                    color=col,
                    ecolor=col,
                    ms=4.5,
                    mec="white",
                    mew=0.4,
                    capsize=2.2,
                    lw=1.15,
                    label=lab if i == 0 else None,
                )
        ax.set_xlim(-5.0, 17.5)
        ax.set_ylim(-0.55, 2.55)
        ax.set_yticks([2, 1, 0])
        ax.set_yticklabels(s_labs if letter == "c" else [], fontsize=6.9)
        ax.set_xlabel("Primary-rule MSE reduction (%)", fontsize=7.1)
        ax.set_title(title, loc="left", pad=5, fontsize=7.3, color="#0F172A")
        figure_panel_tag(fig, tx, 0.482, letter)

    fig.legend(*ax_c.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.53, 0.015), ncol=3, fontsize=6.7, columnspacing=1.2)
    return export_figure(fig, OUT_SUPP, "Supplementary_Figure_13")


def build_s15() -> dict:
    apply_nc_rcparams()
    t = pd.read_csv(PLOT_DATA_DIR / "ExternalValidation/results_by_campaign_ion.csv")
    variables = ["Chloride_1", "Fluoride_1", "Nitrate_nitrogen_1", "Sulfate_1"]
    labels = ["Chloride", "Fluoride", "Nitrate-N", "Sulfate"]

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 148.0 * MM_TO_IN))
    positions = [
        ("a", "historical_signature", B, "History + space vs coverage", [0.115, 0.585, 0.345, 0.315], 0.018, 0.940),
        ("b", "spatial_only", B, "Space kernel vs coverage", [0.555, 0.585, 0.345, 0.315], 0.495, 0.940),
        ("c", "historical_signature", RAND, "History + space vs random", [0.115, 0.130, 0.345, 0.315], 0.018, 0.485),
        ("d", "spatial_only", RAND, "Space kernel vs random", [0.555, 0.130, 0.345, 0.315], 0.495, 0.485),
    ]
    im_ref = None
    for letter, kname, comp, title, rect, tx, ty in positions:
        ax = fig.add_axes(rect)
        q = t.loc[t.kernel.eq(kname)].groupby(["variable", "n_sampled", "method"])["standardized_mse"].mean().unstack("method")
        m = (100.0 * (1.0 - q[P] / q[comp])).unstack("n_sampled").reindex(variables)
        im_ref = annotated_matrix(
            ax,
            m.to_numpy(float),
            ["10", "20", "30"],
            labels if letter in ("a", "c") else ["", "", "", ""],
            cmap=DIV_NPG,
            vmin=-100.0,
            vmax=100.0,
            fmt="+.1f",
            fontsize=6.5,
        )
        ax.set_xlabel("New samples per fold (n)", fontsize=7.0)
        ax.set_title(title, loc="left", pad=5, fontsize=7.6, color="#0F172A")
        figure_panel_tag(fig, tx, ty, letter)

    cax = fig.add_axes([0.916, 0.250, 0.016, 0.520])
    cb = fig.colorbar(im_ref, cax=cax, ticks=[-100, -50, 0, 50, 100])
    cb.ax.tick_params(labelsize=6.3)
    cb.outline.set_linewidth(0.45)
    cb.set_label("Primary-rule MSE reduction (% · + favors Info rule)", fontsize=6.7, labelpad=3)

    return export_figure(fig, OUT_SUPP, "Supplementary_Figure_15")


def build_s16() -> dict:
    apply_nc_rcparams()
    t = pd.read_csv(PLOT_DATA_DIR / "StrengthenedValidation/calibrated_interval_summary.csv")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 152.0 * MM_TO_IN))
    panels = [
        ("a", "actual_coverage", 0.90, "Interval coverage (%)", "90% observation coverage", 100.0, [0.092, 0.595, 0.370, 0.310], 0.015, 0.945),
        ("b", "actual_coverage", 0.95, "Interval coverage (%)", "95% observation coverage", 100.0, [0.575, 0.595, 0.385, 0.310], 0.495, 0.945),
        ("c", "interval_score", 0.90, "Mean interval score (C units)", "90% interval score (lower = better)", 1.0, [0.092, 0.145, 0.370, 0.310], 0.015, 0.490),
        ("d", "interval_score", 0.95, "Mean interval score (C units)", "95% interval score (lower = better)", 1.0, [0.575, 0.145, 0.385, 0.310], 0.495, 0.490),
    ]
    for letter, metric, nom, yl, title, scale, rect, tx, ty in panels:
        ax = fig.add_axes(rect)
        for m in [P, B]:
            for iv, ls, mk, lab in [("direct_GP", "--", "o", "Direct GP"), ("historical_spatial_calibration", "-", "s", "Calibrated")]:
                q = t.loc[t.method.eq(m) & t.nominal.eq(nom) & t.interval.eq(iv)].sort_values("budget_fraction")
                ax.plot(
                    100 * q["budget_fraction"],
                    scale * q[metric],
                    ls=ls,
                    marker=mk,
                    ms=3.8,
                    mec="white",
                    mew=0.35,
                    c=METHOD_COL[m],
                    lw=1.5 if iv != "direct_GP" else 1.15,
                    label=f"{METHOD_SHORT[m]}: {lab}",
                )
        ax.set_xticks([10, 20, 30, 50])
        ax.set_xlabel("Sampled candidate pool (%)", fontsize=7.1)
        ax.set_ylabel(yl, fontsize=7.1)
        ax.set_title(title, loc="left", pad=5, fontsize=7.5, color="#0F172A")
        if letter in ("a", "b"):
            ax.axhline(100 * nom, color="#475569", lw=0.75, ls=":")
            ax.set_ylim(68, 103)
            ratio = 1.974 if nom == 0.90 else 1.959
            ax.text(
                0.96,
                0.04,
                f"Calibrated width = {ratio:.3f}× direct GP\n(shared 2023 6-block multiplier)",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=6.1,
                color="#0F172A",
                bbox={"facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "lw": 0.45, "pad": 2.0},
            )
        figure_panel_tag(fig, tx, ty, letter)

    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.53, 0.012), ncol=2, fontsize=6.7, columnspacing=1.5)
    return export_figure(fig, OUT_SUPP, "Supplementary_Figure_16")


def build_all_priority_supp() -> list[dict]:
    return [build_s1(), build_s11(), build_s12(), build_s13(), build_s15(), build_s16()]


if __name__ == "__main__":
    build_all_priority_supp()
