"""Reproduce Supplementary Figures 18–20 as embedded in the decision-focused SI."""
from __future__ import annotations

import json
import math
import sys
from io import StringIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

BASE_NC = Path(__file__).resolve().parents[1]
BASE_EST = BASE_NC / "Code_Data" / "Data"
HK_ROOT = BASE_NC / "Hong_Kong_Validation"
SCRATCH = BASE_NC / "FigureInputs" / "Maturity_Calibration_GHSL"
OUT_FIG = BASE_NC / "RenderedFigures"
OUT_FIG.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE_NC / "Plotting"))
import nc_style as ns
ns.apply_nc_rcparams()

# Import phase0 data loaders cleanly
sys.path.insert(0, str(BASE_NC / "Diagnostics"))
import phase0_maturity_diagnostic as p0


def save_multi(fig: plt.Figure, stem: str, dpi_png: int = 600, also_svg_tiff: bool = False):
    fig.savefig(OUT_FIG / f"{stem}.png", dpi=dpi_png, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_FIG / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
    if also_svg_tiff:
        fig.savefig(OUT_FIG / f"{stem}.svg", bbox_inches="tight", pad_inches=0.05)
        fig.savefig(OUT_FIG / f"{stem}.tiff", dpi=dpi_png, bbox_inches="tight", pad_inches=0.05,
                    pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print(f"Saved {stem} -> {OUT_FIG}")


def build_all():
    # Gather all computed datasets
    hk0 = p0.analyze_hk_correlation()
    cd_reg = p0.analyze_chengdu_regional()
    cd_pre = p0.analyze_chengdu_prescreened()
    dr0 = p0.analyze_deadrun()

    hk_cal = pd.read_csv(SCRATCH / "phase1_hk_interval_calibration.csv")
    dr_cal = pd.read_csv(SCRATCH / "phase1_deadrun_interval_calibration.csv")
    cd_cal = pd.read_csv(BASE_EST / "StrengthenedValidation" / "calibrated_interval_summary.csv")

    traj_df = pd.read_csv(SCRATCH / "phase2_ghsl_trajectories.csv")
    cd_245_ghsl = pd.read_csv(SCRATCH / "phase2_chengdu_245_ghsl.csv")
    cd_targ_ghsl = pd.read_csv(SCRATCH / "phase2_chengdu_1000targets_ghsl.csv")
    hk_81_ghsl = pd.read_csv(SCRATCH / "phase2_hk_81_ghsl.csv")

    # =====================================================================
    df30, df_pre, df_dr = cd_reg["df30"], cd_pre["df"], dr0["df"]
    n_shades = {1000:"#BFD4E6",2000:"#8FB3D4",4000:"#5F8FC0",8000:"#3C5488",16000:"#1D2F59"}
    # SUPPLEMENTARY FIGURE 18: MATURITY REGIME DIAGNOSTICS (4 PANELS)
    # =====================================================================
    fig, axes = plt.subplots(2, 2, figsize=(ns.DOUBLE_COL_IN, 145.0 * ns.MM_TO_IN))
    plt.subplots_adjust(hspace=0.38, wspace=0.30, left=0.08, right=0.98, top=0.94, bottom=0.08)

    L_hk_exp = float(hk0["p_exp_all"][1])
    L_hk_gau = float(hk0["p_gau_all"][1])
    L_hk_inf = float(hk0["p_exp_inf"][1])
    hk_d_geom = math.sqrt(hk0["area_hk_hull_km2"] / 13.0)
    hk_nn = hk0["pred_nn_km"]["information_coverage_route"]

    # Panel a: d_geom / L
    ax = axes[0, 0]
    for N, grp in df30.groupby("candidate_pool_size"):
        ax.plot(grp["d_geom_over_L"], grp["mean_variance_reduction_pct"], "-o",
                color=n_shades[N], ms=3.5, lw=1.05, label=f"Chengdu N={N//1000}k")
    ax.plot(df_pre["d_geom_over_L"], df_pre["mse_red_vs_cov_pct"], "-s", color=ns.NPG["coral"], ms=4.5, lw=1.4, label="Chengdu 2024")
    ax.plot(df_dr["d_geom_over_L"], df_dr["mse_red_vs_cov_pct"], "-^", color=ns.NPG["teal"], ms=5.0, lw=1.4, label="Dead Run")
    ax.errorbar([hk_d_geom / L_hk_exp], [hk0["hk_mse_red_vs_cov"]],
                xerr=[[max(0, hk_d_geom/L_hk_exp - min(hk_d_geom/L_hk_exp, hk_d_geom/L_hk_gau, hk_d_geom/L_hk_inf))],
                      [max(0, max(hk_d_geom/L_hk_exp, hk_d_geom/L_hk_gau, hk_d_geom/L_hk_inf) - hk_d_geom/L_hk_exp)]],
                fmt="*", color=ns.NPG["umber"], ms=8.0, capsize=2.5, lw=1.0, label="Hong Kong 5-fold")
    ax.axhline(0, color=ns.NPG["slate"], ls="--", lw=0.7)
    ax.axvline(1.0, color="#94A3B8", ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Geometric spacing / correlation length ($d_{\\mathrm{geom}} / L$)")
    ax.set_ylabel("Reduction vs coverage + route (%)")
    ax.set_title("Gain vs geometric $d_s / L$ (shows N-splitting)", loc="left", pad=4)
    ax.legend(fontsize=5.5, loc="upper right", ncol=2, columnspacing=0.6)
    ax.set_ylim(-10, 84)

    # Panel b: d_NN / L
    ax = axes[0, 1]
    for N, grp in df30.groupby("candidate_pool_size"):
        ax.plot(grp["d_prim_nn_over_L"], grp["mean_variance_reduction_pct"], "-o", color=n_shades[N], ms=3.5, lw=1.05)
    ax.plot(df_pre["d_prim_nn_over_L"], df_pre["mse_red_vs_cov_pct"], "-s", color=ns.NPG["coral"], ms=4.5, lw=1.4)
    ax.plot(df_dr["d_prim_nn_over_L"], df_dr["mse_red_vs_cov_pct"], "-^", color=ns.NPG["teal"], ms=5.0, lw=1.4)
    ax.errorbar([hk_nn / L_hk_exp], [hk0["hk_mse_red_vs_cov"]],
                xerr=[[max(0, hk_nn/L_hk_exp - min(hk_nn/L_hk_exp, hk_nn/L_hk_gau, hk_nn/L_hk_inf))],
                      [max(0, max(hk_nn/L_hk_exp, hk_nn/L_hk_gau, hk_nn/L_hk_inf) - hk_nn/L_hk_exp)]],
                fmt="*", color=ns.NPG["umber"], ms=8.0, capsize=2.5, lw=1.0)
    ax.axhline(0, color=ns.NPG["slate"], ls="--", lw=0.7)
    ax.axvline(1.0, color="#94A3B8", ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Selected median NN spacing / L ($d_{\\mathrm{NN}} / L$)")
    ax.set_ylabel("Reduction vs coverage + route (%)")
    ax.set_title("Gain vs selected nearest-neighbor $d_{\\mathrm{NN}} / L$", loc="left", pad=4)
    ax.set_ylim(-10, 84)

    # Panel c: Site overlap vs k/N (explains the exact mechanism!)
    ax = axes[1, 0]
    for N, grp in df30.groupby("candidate_pool_size"):
        ax.plot(grp["budget_fraction"] * 100.0, grp["site_overlap_frac"] * 100.0, "-o",
                color=n_shades[N], ms=3.5, lw=1.05, label=f"Chengdu N={N//1000}k")
    ax.plot([10.6, 20.5, 30.6, 50.6], [73.2, 97.8, 97.7, 97.6], "-s", color=ns.NPG["coral"], ms=4.5, lw=1.4, label="Chengdu 2024")
    ax.plot([12.6, 25.3, 37.9], [24.0, 41.0, 51.3], "-^", color=ns.NPG["teal"], ms=5.0, lw=1.4, label="Dead Run")
    ax.plot([20.1], [32.3], "*", color=ns.NPG["umber"], ms=8.5, label="Hong Kong 5-fold")
    ax.axvline(2.5, color=ns.NPG["coral"], ls=":", lw=0.8)
    ax.axvline(10.0, color=ns.NPG["slate"], ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 62.0)
    ax.set_ylim(15, 105)
    ax.set_xlabel("Sampling fraction of candidate pool, k/N (%)")
    ax.set_ylabel("Primary vs coverage site overlap (%)")
    ax.set_title("Coverage-gate exhaustion drives site convergence", loc="left", pad=4)
    ax.legend(fontsize=5.5, loc="lower left", ncol=2, columnspacing=0.6)

    # Panel d: Hong Kong empirical residual correlogram
    ax = axes[1, 1]
    bdf = hk0["bins"]
    ax.errorbar(bdf["d_mean"], bdf["mean_corr"], yerr=bdf["se_corr"], fmt="o",
                color=ns.NPG["navy"], ms=4.0, capsize=2.2, lw=1.0, label="Binned residual r (±1 SE)")
    dg = np.linspace(0.05, 38.0, 200)
    ax.plot(dg, hk0["p_exp_all"][0] * np.exp(-dg / L_hk_exp), "-", color=ns.NPG["coral"], lw=1.4,
            label=f"Exp (all pairs): L = {L_hk_exp:.2f} km")
    ax.plot(dg, hk0["p_gau_all"][0] * np.exp(-0.5 * (dg / L_hk_gau) ** 2), "--", color=ns.NPG["teal"], lw=1.2,
            label=f"Gaussian: L = {L_hk_gau:.2f} km")
    ax.plot(dg, hk0["p_exp_inf"][2] + hk0["p_exp_inf"][0] * np.exp(-dg / L_hk_inf), ":", color=ns.NPG["umber"], lw=1.2,
            label=f"Exp+floor: L = {L_hk_inf:.2f} km")
    ax.axhline(0, color=ns.NPG["slate"], ls="--", lw=0.7)
    ax.text(0.45, 0.56, "Same-river (n=111):\nmean r = 0.473\nCross-river (n=3,129):\nmean r = 0.047",
            transform=ax.transAxes, fontsize=5.8, color=ns.NPG["slate_dark"],
            bbox=dict(boxstyle="round,pad=0.22", fc=ns.NPG["slate_pale"], ec="#CBD5E1", lw=0.45))
    ax.set_xlim(0, 36)
    ax.set_ylim(-0.05, 0.72)
    ax.set_xlabel("Inter-station great-circle distance (km)")
    ax.set_ylabel("Empirical residual correlation (2023–2024)")
    ax.set_title("Hong Kong spatial correlation range (81 stations)", loc="left", pad=4)
    ax.legend(fontsize=5.5, loc="upper right")

    ns.figure_panel_tag(fig, 0.015, 0.985, "a")
    ns.figure_panel_tag(fig, 0.515, 0.985, "b")
    ns.figure_panel_tag(fig, 0.015, 0.490, "c")
    ns.figure_panel_tag(fig, 0.515, 0.490, "d")
    save_multi(fig, "Supplementary_Figure_18", dpi_png=450)

    # =====================================================================
    # SUPPLEMENTARY FIGURE 19: THREE-CITY INTERVAL CALIBRATION DIAGNOSTICS
    # =====================================================================
    fig, axes = plt.subplots(1, 3, figsize=(ns.DOUBLE_COL_IN, 74.0 * ns.MM_TO_IN))
    plt.subplots_adjust(wspace=0.33, left=0.07, right=0.98, top=0.88, bottom=0.18)

    # Panel a: Hong Kong 2025 coverage across all 5 policies (90% nominal)
    ax = axes[0]
    pols_hk = ["information_coverage_route", "coverage_route", "history", "maximin", "random"]
    pol_lbls = ["Info", "Cov", "Hist", "Maxi", "Rand"]
    xh = np.arange(len(pols_hk))
    d_cov = [hk_cal[(hk_cal.policy == p) & (hk_cal.nominal == 0.90) & (hk_cal.interval == "direct_Gaussian")]["actual_coverage"].iloc[0] * 100 for p in pols_hk]
    c_cov = [hk_cal[(hk_cal.policy == p) & (hk_cal.nominal == 0.90) & (hk_cal.interval == "historical_LOYO_calibration")]["actual_coverage"].iloc[0] * 100 for p in pols_hk]
    ax.bar(xh - 0.18, d_cov, 0.34, color=ns.NPG["slate"], label="Direct Gaussian")
    ax.bar(xh + 0.18, c_cov, 0.34, color=ns.NPG["coral"], label="LOYO calibrated")
    ax.axhline(90.0, color=ns.NPG["coral_dark"], ls="--", lw=0.8)
    ax.set_xticks(xh)
    ax.set_xticklabels(pol_lbls, fontsize=6.5)
    ax.set_ylim(75, 110)
    ax.set_ylabel("2025 coverage at 90% nom. (%)")
    ax.set_title("Hong Kong (2025, 972 st.-mo.)", loc="left", pad=4)
    ax.legend(fontsize=5.4, loc="upper center", ncol=2, columnspacing=0.6, frameon=False)

    # Panel b: Baltimore Dead Run coverage across n = 10, 20, 30 (Direct vs LOSO vs SpatialCV)
    ax = axes[1]
    ns_dr = [10, 20, 30]
    xd = np.arange(3)
    for off, iv, col, lbl in [
        (-0.24, "direct_GP", ns.NPG["slate"], "Direct GP"),
        (0.0, "historical_LOSO_calibration", ns.NPG["teal"], "Hist. LOSO"),
        (0.24, "historical_spatialCV_calibration", ns.NPG["periwinkle"], "Spatial CV"),
    ]:
        vals = [dr_cal[(dr_cal.method == "information_coverage_route") & (dr_cal.n_sampled == nb) & (dr_cal.nominal == 0.90) & (dr_cal.interval == iv)]["actual_coverage"].iloc[0] * 100 for nb in ns_dr]
        ax.bar(xd + off, vals, 0.22, color=col, label=lbl)
    ax.axhline(90.0, color=ns.NPG["coral_dark"], ls="--", lw=0.8)
    ax.set_xticks(xd)
    ax.set_xticklabels([f"n={nb}" for nb in ns_dr], fontsize=6.5)
    ax.set_ylim(68, 111)
    ax.set_ylabel("Held-out coverage at 90% nom. (%)")
    ax.set_title("Baltimore Dead Run (4 campaigns)", loc="left", pad=4)
    ax.legend(fontsize=5.2, loc="upper center", ncol=3, columnspacing=0.45, handletextpad=0.25, frameon=False)

    # Panel c: Baltimore Dead Run Proper Interval Score (90% nom., Primary vs Coverage+Route)
    ax = axes[2]
    for m_key, col, ls_dir, ls_cal, lbl_base in [
        ("information_coverage_route", ns.NPG["coral"], "--", "-", "Info rule"),
        ("coverage_route", ns.NPG["slate"], "--", "-", "Cov + route"),
    ]:
        s_dir = [dr_cal[(dr_cal.method == m_key) & (dr_cal.n_sampled == nb) & (dr_cal.nominal == 0.90) & (dr_cal.interval == "direct_GP")]["interval_score"].iloc[0] for nb in ns_dr]
        s_los = [dr_cal[(dr_cal.method == m_key) & (dr_cal.n_sampled == nb) & (dr_cal.nominal == 0.90) & (dr_cal.interval == "historical_LOSO_calibration")]["interval_score"].iloc[0] for nb in ns_dr]
        ax.plot(ns_dr, s_dir, f"{ls_dir}o", color=col, ms=4.0, lw=1.1, alpha=0.65, label=f"{lbl_base} (direct)")
        ax.plot(ns_dr, s_los, f"{ls_cal}s", color=col, ms=4.5, lw=1.5, label=f"{lbl_base} (LOSO cal.)")
    ax.set_xticks(ns_dr)
    ax.set_xlabel("Samples per fold (n)")
    ax.set_ylabel("90% proper interval score (lower = better)")
    ax.set_title("Dead Run interval score (LOSO cuts 28–40%)", loc="left", pad=4)
    ax.legend(fontsize=5.3, loc="upper right")

    ns.figure_panel_tag(fig, 0.010, 0.965, "a")
    ns.figure_panel_tag(fig, 0.345, 0.965, "b")
    ns.figure_panel_tag(fig, 0.675, 0.965, "c")
    save_multi(fig, "Supplementary_Figure_19", dpi_png=450)

    # =====================================================================
    # SUPPLEMENTARY FIGURE 20: GHSL WITHIN-CITY URBANIZATION GRADIENT TESTS
    # =====================================================================
    fig, axes = plt.subplots(2, 2, figsize=(ns.DOUBLE_COL_IN, 145.0 * ns.MM_TO_IN))
    plt.subplots_adjust(hspace=0.38, wspace=0.30, left=0.08, right=0.98, top=0.94, bottom=0.08)

    # Panel a: Chengdu 1,000 targets variance gain vs distance from urban core
    ax = axes[0, 0]
    cls_col_map = {"Established_core": ns.NPG["navy"], "Recent_expansion": ns.NPG["teal"], "Low_built_fringe": ns.NPG["coral"]}
    for cls, lbl in [("Low_built_fringe", "Outer fringe (n=944)"), ("Recent_expansion", "Recent expansion (n=41)"), ("Established_core", "Established core (n=15)")]:
        sub = cd_targ_ghsl[cd_targ_ghsl.urban_class == cls]
        ax.scatter(sub["dist_core_km"], sub["baseline_minus_information"], s=8, alpha=0.45, color=cls_col_map[cls], edgecolors="none", label=lbl)
    # Binned running median line
    bins_d = np.linspace(0, 110, 12)
    bx, by = [], []
    for lo, hi in zip(bins_d[:-1], bins_d[1:]):
        m = (cd_targ_ghsl["dist_core_km"] >= lo) & (cd_targ_ghsl["dist_core_km"] < hi)
        if m.sum() >= 10:
            bx.append(cd_targ_ghsl.loc[m, "dist_core_km"].median())
            by.append(cd_targ_ghsl.loc[m, "baseline_minus_information"].median())
    ax.plot(bx, by, "-o", color="#0F172A", lw=1.4, ms=3.5, label="Binned median")
    ax.axhline(0, color=ns.NPG["slate"], ls="--", lw=0.7)
    ax.set_xlabel("Distance from Chengdu urban core (km)")
    ax.set_ylabel("Paired variance gain (cov. − info.)")
    ax.set_title("Chengdu blind spots expand outward (ρ=+0.64, p=6e-116)", loc="left", pad=4)
    ax.legend(fontsize=5.5, loc="upper left")

    # Panel b: Chengdu 2024 chemical residual |R| vs 2000-2020 built-up change (honest null!)
    ax = axes[0, 1]
    obs24 = cd_245_ghsl[cd_245_ghsl["chemical_observed"] == True].copy()
    for cls, lbl in [("Established_core", "Established core"), ("Recent_expansion", "Recent expansion"), ("Low_built_fringe", "Low-built fringe")]:
        sub = obs24[obs24.urban_class == cls]
        ax.scatter(sub["d_built_00_20"] * 100.0, sub["abs_R"], s=20, alpha=0.80, color=cls_col_map[cls],
                   edgecolors="white", lw=0.4, label=lbl)
    # Highlight 2024 turnover sites
    turn24 = obs24[obs24["turn_2024"] == True]
    ax.scatter(turn24["d_built_00_20"] * 100.0, turn24["abs_R"], s=58, facecolors="none",
               edgecolors="#0F172A", lw=1.1, label="2024 top-20% turnover (n=4)")
    ax.text(0.47, 0.78, "Spearman ρ = +0.041 (p = 0.71)\nKruskal–Wallis p = 0.91\n(Hidden |R| spans all zones)",
            transform=ax.transAxes, fontsize=5.6, va="top", color=ns.NPG["slate_dark"],
            bbox=dict(boxstyle="round,pad=0.22", fc=ns.NPG["slate_pale"], ec="#CBD5E1", lw=0.45))
    ax.set_ylim(-0.06, 2.15)
    ax.set_xlabel("2000–2020 built-up expansion within 1 km (pp)")
    ax.set_ylabel("2024 chemical residual magnitude |R|")
    ax.set_title("Chengdu chemical surprises do not follow land-use age", loc="left", pad=4)
    ax.legend(fontsize=5.3, loc="upper left", ncol=2, columnspacing=0.5, handletextpad=0.25)

    # Panel c: Hong Kong 81 stations 2025 MAE vs 2020 built-up fraction
    ax = axes[1, 0]
    sc = ax.scatter(hk_81_ghsl["built_2020"] * 100.0, hk_81_ghsl["mae_2025"],
                    c=hk_81_ghsl["misclass_months_2025"], cmap="YlOrRd", s=24, edgecolors="#334155", lw=0.45)
    cb = plt.colorbar(sc, ax=ax, fraction=0.042, pad=0.02)
    cb.set_label("2025 misclass. mo.", fontsize=5.8)
    cb.ax.tick_params(labelsize=5.5)
    # Linear trend visual guide
    z_fit = np.polyfit(hk_81_ghsl["built_2020"] * 100.0, hk_81_ghsl["mae_2025"], 1)
    xg = np.linspace(0, hk_81_ghsl["built_2020"].max() * 100.0, 100)
    ax.plot(xg, np.polyval(z_fit, xg), "--", color=ns.NPG["navy"], lw=1.2)
    ax.text(0.40, 0.95, "MAE vs Built_2020:\nρ = +0.307 (p = 0.0054)\nMisclass. vs ΔBuilt:\nρ = +0.200 (p = 0.073, NS)",
            transform=ax.transAxes, fontsize=5.4, va="top", color=ns.NPG["navy_dark"],
            bbox=dict(boxstyle="round,pad=0.20", fc=ns.NPG["navy_pale"], ec=ns.NPG["navy"], lw=0.45))
    ax.set_ylim(-0.01, 0.43)
    ax.set_xlabel("2020 built-up surface within 1 km (%)")
    ax.set_ylabel("Station 2025 nitrate MAE (log1p)")
    ax.set_title("Hong Kong nitrate volatility rises with urbanization", loc="left", pad=4)

    # Panel d: Absolute GHSL built-up fraction (%) across all 3 cities (1975-2020)
    ax = axes[1, 1]
    for dom, lbl, col, mk in [
        ("Baltimore_DeadRun", "Baltimore Dead Run (+3.9%)", ns.NPG["teal"], "^"),
        ("HongKong_81Hull", "Hong Kong 81-station hull (+28%)", ns.NPG["navy"], "s"),
        ("Chengdu_245Hull", "Chengdu 245-site hull (+128%)", ns.NPG["salmon"], "D"),
        ("Chengdu_Regional", "Chengdu regional extent (+133%)", ns.NPG["coral"], "o"),
    ]:
        sub = traj_df[traj_df.domain == dom].sort_values("epoch")
        ax.plot(sub["epoch"], sub["built_frac_pct"], f"-{mk}", color=col, lw=1.5, ms=4.5, label=lbl)
    ax.set_xticks([1975, 1990, 2000, 2010, 2020])
    ax.set_xlabel("GHSL epoch (year)")
    ax.set_ylabel("Domain built-up surface fraction (%)")
    ax.set_title("Absolute built-up levels across three urban stages", loc="left", pad=4)
    ax.legend(fontsize=5.5, loc="center left")

    ns.figure_panel_tag(fig, 0.015, 0.985, "a")
    ns.figure_panel_tag(fig, 0.515, 0.985, "b")
    ns.figure_panel_tag(fig, 0.015, 0.490, "c")
    ns.figure_panel_tag(fig, 0.515, 0.490, "d")
    save_multi(fig, "Supplementary_Figure_20", dpi_png=450)


if __name__ == "__main__":
    build_all()
