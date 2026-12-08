"""Reproduce the original cross-city synthesis (now Figure 7) from archived source tables."""
import argparse
from io import StringIO
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import nc_style as ns


def draw(data, out):
    ns.apply_nc_rcparams()
    archive = data / "Maturity_Calibration_GHSL"
    diagnostic = json.loads((archive / "phase0_diagnostic_summary.json").read_text(encoding="utf-8"))
    records = (data / "Main_Figures/Figure_1_Source_Data.txt").read_text(encoding="utf-8-sig").splitlines()
    start = next(i for i, row in enumerate(records) if row.startswith("candidate_pool_size,budget,"))
    df30 = pd.read_csv(StringIO("\n".join(records[start:])))
    df_pre = pd.DataFrame(diagnostic["chengdu_prescreened"])
    df_dr = pd.DataFrame(diagnostic["deadrun"])
    hk_cal = pd.read_csv(archive / "phase1_hk_interval_calibration.csv")
    dr_cal = pd.read_csv(archive / "phase1_deadrun_interval_calibration.csv")
    cd_cal = pd.read_csv(archive / "chengdu_interval_by_budget.csv")
    traj_df = pd.read_csv(archive / "phase2_ghsl_trajectories.csv")
    cd_targ_ghsl = pd.read_csv(archive / "phase2_chengdu_1000targets_ghsl.csv")
    hk_81_ghsl = pd.read_csv(archive / "phase2_hk_81_ghsl.csv")
    fig = plt.figure(figsize=(ns.DOUBLE_COL_IN, 148.0 * ns.MM_TO_IN))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.30,
                           left=0.08, right=0.98, top=0.94, bottom=0.08)

    # --- Panel a: Placement convergence vs selection fraction k/N ---
    ax = fig.add_subplot(gs[0, 0])

    n_shades = {1000: "#BFD4E6", 2000: "#8FB3D4", 4000: "#5F8FC0", 8000: "#3C5488", 16000: "#1D2F59"}
    for N, grp in df30.groupby("candidate_pool_size"):
        ax.plot(grp["budget_fraction"] * 100.0, grp["mean_variance_reduction_pct"], "-o",
                color=n_shades[N], ms=3.5, lw=1.05, label=f"Chengdu N={N//1000}k (model J)")
    ax.plot(df_pre["k_over_N"] * 100.0, df_pre["mse_red_vs_cov_pct"], "-s",
            color=ns.NPG["coral"], ms=4.5, lw=1.4, zorder=5, label="Chengdu 2024 replay (MSE)")
    ax.plot(df_dr["k_over_N"] * 100.0, df_dr["mse_red_vs_cov_pct"], "-^",
            color=ns.NPG["teal"], ms=5.0, lw=1.45, zorder=6, label="Baltimore Dead Run (MSE)")
    ax.plot([13.0 / 64.8 * 100.0], [diagnostic["hk"]["mse_red_vs_cov_pct"]], "*",
            color=ns.NPG["umber"], ms=8.5, zorder=7, label="Hong Kong 5-fold (MSE)")

    ax.axhline(0, color=ns.NPG["slate"], ls="--", lw=0.7)
    ax.axvline(2.5, color=ns.NPG["coral"], ls=":", lw=0.85, alpha=0.85)
    ax.axvspan(10.0, 62.0, color=ns.NPG["slate_pale"], alpha=0.8, zorder=0)
    ax.text(2.5 * 1.15, 36.5, "Peak at\nk/N = 2.5%", fontsize=6.2, color=ns.NPG["coral_dark"], ha="left", va="top")
    ax.text(32.0, 56.0, "Mature roster\n(k/N >= 10%)\nOverlap 97–98%\nin Chengdu",
            fontsize=5.8, color=ns.NPG["slate_dark"], ha="center", va="center", zorder=8,
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CBD5E1", lw=0.55, alpha=0.96))
    ax.annotate("Dead Run n=10\n(+75.8%, d/L=1.21)", xy=(12.6, 75.8), xytext=(1.2, 68.0),
                fontsize=6.0, color=ns.NPG["teal_dark"],
                arrowprops=dict(arrowstyle="->", color=ns.NPG["teal_dark"], lw=0.7, shrinkA=1, shrinkB=3))
    ax.set_xscale("log")
    ax.set_xlim(0.05, 62.0)
    ax.set_ylim(-10, 84)
    ax.set_xlabel("Sampling fraction of candidate pool, k/N (%)")
    ax.set_ylabel("Reduction vs coverage + route (%)")
    ax.set_title("Placement convergence across selection fraction", loc="left", pad=5)
    ax.legend(fontsize=5.6, loc="upper left", ncol=1, handlelength=1.4, labelspacing=0.28)

    # --- Panel b: Three-city prediction-interval calibration (nominal 90% & 95%) ---
    ax = fig.add_subplot(gs[0, 1])
    # Extract exact primary-rule 90% and 95% coverages + width ratios
    cd_p90_dir = cd_cal[(cd_cal.method == "information_coverage_route") & (cd_cal.nominal == 0.90) & (cd_cal.interval == "direct_GP")]["actual_coverage"].mean() * 100
    cd_p90_cal = cd_cal[(cd_cal.method == "information_coverage_route") & (cd_cal.nominal == 0.90) & (cd_cal.interval == "historical_spatial_calibration")]["actual_coverage"].mean() * 100
    cd_p95_dir = cd_cal[(cd_cal.method == "information_coverage_route") & (cd_cal.nominal == 0.95) & (cd_cal.interval == "direct_GP")]["actual_coverage"].mean() * 100
    cd_p95_cal = cd_cal[(cd_cal.method == "information_coverage_route") & (cd_cal.nominal == 0.95) & (cd_cal.interval == "historical_spatial_calibration")]["actual_coverage"].mean() * 100

    hk_p90_dir = hk_cal[(hk_cal.policy == "information_coverage_route") & (hk_cal.nominal == 0.90) & (hk_cal.interval == "direct_Gaussian")]["actual_coverage"].iloc[0] * 100
    hk_p90_cal = hk_cal[(hk_cal.policy == "information_coverage_route") & (hk_cal.nominal == 0.90) & (hk_cal.interval == "historical_LOYO_calibration")]["actual_coverage"].iloc[0] * 100
    hk_p95_dir = hk_cal[(hk_cal.policy == "information_coverage_route") & (hk_cal.nominal == 0.95) & (hk_cal.interval == "direct_Gaussian")]["actual_coverage"].iloc[0] * 100
    hk_p95_cal = hk_cal[(hk_cal.policy == "information_coverage_route") & (hk_cal.nominal == 0.95) & (hk_cal.interval == "historical_LOYO_calibration")]["actual_coverage"].iloc[0] * 100

    dr20_90_dir = dr_cal[(dr_cal.method == "information_coverage_route") & (dr_cal.n_sampled == 20) & (dr_cal.nominal == 0.90) & (dr_cal.interval == "direct_GP")]["actual_coverage"].iloc[0] * 100
    dr20_90_cal = dr_cal[(dr_cal.method == "information_coverage_route") & (dr_cal.n_sampled == 20) & (dr_cal.nominal == 0.90) & (dr_cal.interval == "historical_LOSO_calibration")]["actual_coverage"].iloc[0] * 100
    dr20_95_dir = dr_cal[(dr_cal.method == "information_coverage_route") & (dr_cal.n_sampled == 20) & (dr_cal.nominal == 0.95) & (dr_cal.interval == "direct_GP")]["actual_coverage"].iloc[0] * 100
    dr20_95_cal = dr_cal[(dr_cal.method == "information_coverage_route") & (dr_cal.n_sampled == 20) & (dr_cal.nominal == 0.95) & (dr_cal.interval == "historical_LOSO_calibration")]["actual_coverage"].iloc[0] * 100

    # Paired bar chart for Nominal 90% (main visual) with Nominal 95% overlay markers + width-ratio tags
    labels_b = ["Chengdu\n2024", "Hong Kong\n2025", "Baltimore\nDead Run"]
    x = np.arange(3)
    w = 0.30
    dir90 = [cd_p90_dir, hk_p90_dir, dr20_90_dir]
    cal90 = [cd_p90_cal, hk_p90_cal, dr20_90_cal]
    dir95 = [cd_p95_dir, hk_p95_dir, dr20_95_dir]
    cal95 = [cd_p95_cal, hk_p95_cal, dr20_95_cal]
    w_ratios = ["x1.97\n(widen)", "x2.09\n(widen)", "x0.54\n(tighten)"]

    b1 = ax.bar(x - w/2, dir90, width=w, color=ns.NPG["slate"], alpha=0.82, edgecolor="#334155", lw=0.5, label="Direct model (90% nom.)")
    b2 = ax.bar(x + w/2, cal90, width=w, color=ns.NPG["coral"], alpha=0.88, edgecolor="#9A1F12", lw=0.5, label="Historical cal. (90% nom.)")
    ax.scatter(x - w/2, dir95, marker="D", s=22, color="white", edgecolor="#1E293B", lw=0.9, zorder=6, label="Direct model (95% nom.)")
    ax.scatter(x + w/2, cal95, marker="D", s=22, color=ns.NPG["navy"], edgecolor="white", lw=0.5, zorder=6, label="Historical cal. (95% nom.)")

    ax.axhline(90.0, color=ns.NPG["coral_dark"], ls="--", lw=0.8, alpha=0.8)
    ax.axhline(95.0, color=ns.NPG["navy"], ls=":", lw=0.8, alpha=0.8)
    ax.text(2.48, 89.2, "90%", fontsize=5.8, color=ns.NPG["coral_dark"], ha="right", va="top")
    ax.text(2.48, 95.4, "95%", fontsize=5.8, color=ns.NPG["navy"], ha="right", va="bottom")

    for i in range(3):
        ax.text(x[i] - w/2, dir90[i] - 3.8, f"{dir90[i]:.1f}%", ha="center", va="top", fontsize=5.8, color="white", fontweight="bold")
        ax.text(x[i] + w/2, cal90[i] - 3.8, f"{cal90[i]:.1f}%", ha="center", va="top", fontsize=5.8, color="white", fontweight="bold")
        tag_col = ns.NPG["teal_dark"] if i == 2 else ns.NPG["coral_dark"]
        ax.text(x[i], 103.5, w_ratios[i], ha="center", va="bottom", fontsize=6.0, color=tag_col, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels_b)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(58, 114)
    ax.set_ylabel("Empirical interval coverage (%)")
    ax.set_title("Bidirectional interval miscalibration & repair", loc="left", pad=5)
    leg_b = ax.legend(fontsize=5.5, loc="lower center", ncol=2, columnspacing=0.75, handletextpad=0.35,
                      frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.96)
    leg_b.get_frame().set_linewidth(0.5)

    # --- Panel c: GHSL 1975-2020 built-up expansion trajectories & station density ---
    ax = fig.add_subplot(gs[1, 0])
    dom_styles = [
        ("Chengdu_Regional", "Chengdu region (+133%, 0.38 sta/km²)", ns.NPG["coral"], "o"),
        ("HongKong_81Hull", "Hong Kong 81-hull (+28%, 1.39 sta/km²)", ns.NPG["navy"], "s"),
        ("Baltimore_DeadRun", "Baltimore Dead Run (+3.9%, 58.7 sta/km²)", ns.NPG["teal"], "^"),
    ]
    for dom, lbl, col, mk in dom_styles:
        sub = traj_df[traj_df.domain == dom].sort_values("epoch")
        base_2000 = sub.loc[sub.epoch == 2000, "built_frac_pct"].iloc[0]
        idx_val = sub["built_frac_pct"] / base_2000 * 100.0
        ax.plot(sub["epoch"], idx_val, f"-{mk}", color=col, lw=1.6, ms=4.5, label=lbl)
        # End label
        y_end = idx_val.iloc[-1]
        dy_off = 0 if dom != "Baltimore_DeadRun" else -10
        ax.text(2020.8, y_end + dy_off, f"{y_end:.0f}", fontsize=6.3, color=col, fontweight="bold", va="center")

    ax.axhline(100, color=ns.NPG["slate"], ls="--", lw=0.7)
    ax.axvline(2000, color="#CBD5E1", ls=":", lw=0.7)
    ax.text(1986, 155, "HK EPD network\nstarted 1986", fontsize=5.8, color=ns.NPG["navy"],
            ha="center", bbox=dict(boxstyle="round,pad=0.2", fc=ns.NPG["navy_pale"], ec=ns.NPG["navy"], lw=0.45))
    ax.annotate("", xy=(1986, 72), xytext=(1986, 138),
                arrowprops=dict(arrowstyle="->", color=ns.NPG["navy"], lw=0.65, ls="--"))
    ax.set_xlim(1972, 2026)
    ax.set_ylim(18, 260)
    ax.set_xticks([1975, 1990, 2000, 2010, 2020])
    ax.set_xlabel("GHSL epoch (year)")
    ax.set_ylabel("Built-up surface index (2000 = 100)")
    ax.set_title("Urbanization trajectories (GHSL 100 m, 1975–2020)", loc="left", pad=5)
    ax.legend(fontsize=5.6, loc="upper left", handlelength=1.4, labelspacing=0.32)

    # --- Panel d: Within-city urbanization gradients (Chengdu blind spots + HK volatility) ---
    # Use a nested 1x2 sub-gridspec inside gs[1, 1] for crystal-clear dual-city axes!
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], wspace=0.44)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1])

    # Left subpanel: Chengdu 1,000 targets variance gain across 3 urbanization classes
    cls_order = ["Established_core", "Recent_expansion", "Low_built_fringe"]
    cls_labels = ["Old\ncore", "Recent\nexpan.", "Outer\nfringe"]
    cls_cols = [ns.NPG["navy"], ns.NPG["salmon"], ns.NPG["coral"]]
    means_cd = [cd_targ_ghsl.loc[cd_targ_ghsl.urban_class == c, "baseline_minus_information"].mean() for c in cls_order]
    ses_cd = [cd_targ_ghsl.loc[cd_targ_ghsl.urban_class == c, "baseline_minus_information"].sem() for c in cls_order]
    x1 = np.arange(3)
    ax_d1.bar(x1, means_cd, yerr=ses_cd, width=0.58, color=cls_cols, edgecolor="#334155", lw=0.5,
              capsize=2.2, error_kw=dict(lw=0.75, capthick=0.75))
    ax_d1.axhline(0, color=ns.NPG["slate"], ls="--", lw=0.65)
    ax_d1.set_xticks(x1)
    ax_d1.set_xticklabels(cls_labels, fontsize=6.2)
    ax_d1.set_ylim(-0.045, 0.165)
    ax_d1.set_ylabel("Mean ΔJ (cov. − info.)")
    ax_d1.set_title("Chengdu blind spots", fontsize=7.2, pad=4)
    ax_d1.text(0.04, 0.94, "KW p=7.0e-12\n|R| vs ΔBuilt: NS", transform=ax_d1.transAxes,
               fontsize=5.6, va="top", color=ns.NPG["slate_dark"],
               bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", lw=0.45))

    # Right subpanel: Hong Kong 81 stations 2025 MAE across built-up tertiles
    t_order = ["Low_built", "Mid_built", "High_built"]
    t_labels = ["Low\nbuilt", "Mid\nbuilt", "High\nbuilt"]
    t_cols = [ns.NPG["mint"], ns.NPG["cyan"], ns.NPG["navy"]]
    means_hk = [hk_81_ghsl.loc[hk_81_ghsl.hk_built_tertile == t, "mae_2025"].mean() for t in t_order]
    ses_hk = [hk_81_ghsl.loc[hk_81_ghsl.hk_built_tertile == t, "mae_2025"].sem() for t in t_order]
    x2 = np.arange(3)
    ax_d2.bar(x2, means_hk, yerr=ses_hk, width=0.58, color=t_cols, edgecolor="#334155", lw=0.5,
              capsize=2.2, error_kw=dict(lw=0.75, capthick=0.75))
    ax_d2.set_xticks(x2)
    ax_d2.set_xticklabels(t_labels, fontsize=6.2)
    ax_d2.set_ylim(0.08, 0.165)
    ax_d2.set_ylabel("2025 nitrate MAE (log1p)")
    ax_d2.set_title("Hong Kong volatility", fontsize=7.2, pad=4)
    ax_d2.text(0.04, 0.94, "ρ=+0.31\np=0.0054", transform=ax_d2.transAxes,
               fontsize=5.7, va="top", color=ns.NPG["navy_dark"],
               bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", lw=0.45))

    # Strict figure-coordinate panel letters
    ns.figure_panel_tag(fig, 0.015, 0.985, "a")
    ns.figure_panel_tag(fig, 0.515, 0.985, "b")
    ns.figure_panel_tag(fig, 0.015, 0.490, "c")
    ns.figure_panel_tag(fig, 0.515, 0.490, "d")

    out.mkdir(parents=True, exist_ok=True)
    for ext, opts in [("png", {"dpi": 600}), ("pdf", {}), ("svg", {}),
                      ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}})]:
        fig.savefig(out / f"Figure_7.{ext}", bbox_inches="tight", pad_inches=.05, **opts)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "FigureInputs")
    parser.add_argument("--out", type=Path, default=root / "RenderedFigures")
    args = parser.parse_args()
    draw(args.data, args.out)
