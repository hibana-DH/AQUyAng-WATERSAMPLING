"""Remaining 10 Supplementary Figures (S2–S10, S14) unified in NPG Classic style (180 mm, no top title)."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle

from nc_style import (
    DIV_NPG,
    DOUBLE_COL_IN,
    MM_TO_IN,
    NPG,
    OUT_SUPP,
    PLOT_DATA_DIR,
    SEQ_MATRIX,
    annotated_matrix,
    apply_nc_rcparams,
    draw_chengdu_water,
    export_figure,
    figure_panel_tag,
    load_osm_segments,
    style_chengdu_map,
)

SOURCE_DATA_ZIP = Path(__file__).resolve().parents[1] / "PlotData" / "supp7_routes.txt"
YEAR_COL = {2023: NPG["navy"], 2024: NPG["teal"]}
SCENS = ["near_matched", "short_correlation", "long_correlation", "regional_shift", "high_new_noise"]
SCEN_COL = {
    "near_matched": NPG["coral"],
    "short_correlation": NPG["teal"],
    "long_correlation": NPG["navy"],
    "regional_shift": NPG["cyan"],
    "high_new_noise": NPG["umber"],
}


def _read(rel: str) -> pd.DataFrame:
    return pd.read_csv(PLOT_DATA_DIR / rel)


def _legacy(name: str) -> pd.DataFrame:
    return pd.read_csv(PLOT_DATA_DIR / f"LegacyFigureInputs/{name}.csv")


def _npg_workflow(ax: plt.Axes, steps: list[tuple[str, str, str]]) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, (head, desc, col) in enumerate(steps):
        y = 0.78 - i * 0.24
        ax.add_patch(
            FancyBboxPatch(
                (0.04, y),
                0.92,
                0.175,
                boxstyle="round,pad=0.0,rounding_size=0.025",
                fc="white",
                ec=col,
                lw=0.95,
            )
        )
        ax.text(0.08, y + 0.118, head, ha="left", va="center", fontsize=7.2, fontweight="bold", color=col)
        ax.text(0.08, y + 0.050, desc, ha="left", va="center", fontsize=6.3, color="#334155")
        if i < len(steps) - 1:
            ax.annotate(
                "",
                xy=(0.50, y - 0.062),
                xytext=(0.50, y - 0.005),
                arrowprops={"arrowstyle": "-|>", "lw": 0.85, "color": NPG["slate"]},
            )


def build_s2() -> dict:
    apply_nc_rcparams()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 150.0 * MM_TO_IN))
    ax_a = fig.add_axes([0.145, 0.595, 0.325, 0.310])
    ax_b = fig.add_axes([0.585, 0.595, 0.380, 0.310])
    ax_c = fig.add_axes([0.110, 0.135, 0.360, 0.315])
    ax_d = fig.add_axes([0.605, 0.135, 0.360, 0.315])

    counts = _read("Revision3Checks/chemistry_record_counts.csv")
    vals = counts.iloc[[0, 1, 3], 1].to_numpy(int)
    ax_a.barh(range(3), vals, height=0.56, color=[NPG["slate"], NPG["cyan"], NPG["navy"]], edgecolor="none")
    ax_a.set_yticks(range(3))
    ax_a.set_yticklabels(["Archived", "Matched", "Matched\nnumeric"], fontsize=6.8)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 4450)
    ax_a.set_xlabel("Analyte records (n)", fontsize=7.1)
    for i, v in enumerate(vals):
        ax_a.text(v + 55, i, f"{v:,}", va="center", fontsize=6.5, color="#0F172A")
    ax_a.set_title("Analyte-record processing", loc="left", pad=5, fontsize=7.6)
    figure_panel_tag(fig, 0.015, 0.945, "a")

    c = _read("OriginalProcessed/chemistry_master_long.csv")
    arrays = [
        c.loc[c.analyte.eq(k) & c.sampling_year.eq(y), "value"].dropna().to_numpy()
        for k in ["TOC", "TC", "IC"]
        for y in [2023, 2024]
    ]
    bp = ax_b.boxplot(
        arrays,
        positions=[0, 1, 3, 4, 6, 7],
        widths=0.62,
        patch_artist=True,
        showfliers=True,
        flierprops={"marker": ".", "markersize": 2.2, "markeredgecolor": NPG["slate"], "alpha": 0.6},
        medianprops={"color": "white", "lw": 1.1},
        whiskerprops={"color": "#475569", "lw": 0.7},
        capprops={"color": "#475569", "lw": 0.7},
    )
    for patch, col in zip(bp["boxes"], [YEAR_COL[2023], YEAR_COL[2024]] * 3):
        patch.set_facecolor(col)
        patch.set_edgecolor("#334155")
        patch.set_linewidth(0.55)
    ax_b.axhline(0, color=NPG["slate"], lw=0.6, ls="--")
    ax_b.set_xticks([0.5, 3.5, 6.5])
    ax_b.set_xticklabels(["TOC", "TC", "IC"])
    ax_b.set_yscale("symlog", linthresh=1)
    ax_b.set_ylabel(r"Concentration (mg L$^{-1}$, symlog)", fontsize=7.1)
    ax_b.legend(
        handles=[Patch(fc=YEAR_COL[y], ec="#334155", lw=0.5, label=str(y)) for y in (2023, 2024)],
        loc="lower right",
        fontsize=6.4,
        ncol=2,
    )
    ax_b.set_title("Archived carbon measurements", loc="left", pad=5, fontsize=7.6)
    figure_panel_tag(fig, 0.505, 0.945, "b")

    modes = ["ICP", "TOC", "pH", "EEM"]
    for j, y in enumerate([2023, 2024]):
        q = c.loc[c.sampling_year.eq(y) & c.spatial_point_id.notna()]
        cnts = [
            q.loc[q.modality.astype(str).str.lower().str.contains(k.lower()), "spatial_point_id"].nunique()
            for k in modes
        ]
        ax_c.bar(np.arange(4) + (j - 0.5) * 0.34, cnts, width=0.32, color=YEAR_COL[y], label=str(y))
    ax_c.set_xticks(range(4))
    ax_c.set_xticklabels(["ICP", "Carbon", "pH", "Fluoresc."])
    ax_c.set_ylabel("Sites with archived records (n)", fontsize=7.1)
    ax_c.legend(title="Campaign", title_fontsize=6.3, fontsize=6.3, loc="upper right")
    ax_c.set_title("Matched modality coverage", loc="left", pad=5, fontsize=7.6)
    figure_panel_tag(fig, 0.015, 0.488, "c")

    vals_qc = counts.iloc[[5, 6, 2, 4], 1].to_numpy(int)
    ax_d.barh(
        range(4),
        vals_qc,
        height=0.56,
        color=[NPG["coral"], NPG["navy"], NPG["slate"], NPG["umber"]],
        edgecolor="none",
    )
    ax_d.set_yticks(range(4))
    ax_d.set_yticklabels(["Negative TOC", "ICP nondetect", "Unmatched", "Solid / extract"], fontsize=6.8)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 132)
    ax_d.set_xlabel("Flagged records (n)", fontsize=7.1)
    for i, v in enumerate(vals_qc):
        ax_d.text(v + 2.5, i, str(v), va="center", fontsize=6.5, color="#0F172A")
    ax_d.set_title("Preserved record-quality flags", loc="left", pad=5, fontsize=7.6)
    figure_panel_tag(fig, 0.505, 0.488, "d")

    return export_figure(fig, OUT_SUPP, "Supplementary_Figure_2")


def build_s3() -> dict:
    apply_nc_rcparams()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 152.0 * MM_TO_IN))
    ax_a = fig.add_axes([0.105, 0.600, 0.360, 0.310])
    ax_b = fig.add_axes([0.580, 0.600, 0.380, 0.310])
    ax_c = fig.add_axes([0.105, 0.140, 0.360, 0.310])
    ax_d = fig.add_axes([0.615, 0.140, 0.345, 0.310])

    t = _legacy("strict_spatial_fold_metrics")
    t = t.loc[t.target.eq("composite2") & t.scheme.eq("grid3x2") & t.model.eq("ridge025")]
    ax_a.axhline(0, color=NPG["slate"], lw=0.7, ls="--")
    for y, dx, mk in [(2023, -0.08, "o"), (2024, +0.08, "s")]:
        q = t.loc[t.sampling_year.eq(y)].sort_values("block")
        ax_a.scatter(
            q["block"] + dx,
            q["skill_vs_training_mean"],
            c=YEAR_COL[y],
            marker=mk,
            s=28,
            edgecolors="white",
            lw=0.4,
            label=str(y),
            zorder=3,
        )
    ax_a.set_xticks(range(6))
    ax_a.set_xlabel("Held-out spatial block (ID)", fontsize=7.1)
    ax_a.set_ylabel("Skill vs training-mean predictor", fontsize=7.1)
    ax_a.legend(loc="lower left", fontsize=6.4)
    ax_a.set_title("Spatial extrapolation across 3 × 2 blocks", loc="left", pad=5, fontsize=7.5)
    figure_panel_tag(fig, 0.015, 0.948, "a")

    tm = _legacy("strict_temporal_metrics")
    vals = [
        tm.loc[tm.train_year.eq(y) & tm.target.eq("composite2") & tm.model.eq(m), "r2_pooled"].iloc[0]
        for y in [2023, 2024]
        for m in ["ridge025", "rbf1"]
    ]
    ax_b.axhline(0, color=NPG["slate"], lw=0.7, ls="--")
    ax_b.bar([0, 1, 2.4, 3.4], vals, width=0.62, color=[NPG["coral"], NPG["navy"]] * 2)
    ax_b.set_xticks([0, 1, 2.4, 3.4])
    ax_b.set_xticklabels(["Ridge\n23→24", "Kernel\n23→24", "Ridge\n24→23", "Kernel\n24→23"], fontsize=6.5)
    ax_b.set_ylim(-1.95, 0.18)
    ax_b.set_ylabel(r"Bidirectional transfer $R^2$", fontsize=7.1)
    for xp, v in zip([0, 1, 2.4, 3.4], vals):
        ax_b.text(xp, v - 0.06, f"{v:.2f}", ha="center", va="top", fontsize=6.4, color="#0F172A")
    ax_b.set_title("Cross-campaign transfer (42 shared sites)", loc="left", pad=5, fontsize=7.5)
    figure_panel_tag(fig, 0.495, 0.948, "b")

    tp = _legacy("ranking_permutation_inference")
    for i, r in enumerate(tp.itertuples()):
        ax_c.plot([r.null_jaccard_p025, r.null_jaccard_p975], [i, i], color="#CBD5E1", lw=3.0, solid_capstyle="round")
        ax_c.scatter(r.null_jaccard_mean, i, c=NPG["slate"], s=28, zorder=3, label="Null mean (999 perms)" if i == 0 else None)
        ax_c.scatter(
            r.top20_jaccard,
            i,
            c=NPG["coral"],
            marker="D",
            s=36,
            edgecolors="white",
            lw=0.45,
            zorder=4,
            label="Observed Jaccard" if i == 0 else None,
        )
    ax_c.set_yticks([0, 1])
    ax_c.set_yticklabels(["2023", "2024"])
    ax_c.set_xlim(0.45, 1.02)
    ax_c.set_ylim(-0.45, 1.55)
    ax_c.set_xlabel("Top-20% priority Jaccard similarity", fontsize=7.1)
    ax_c.legend(loc="lower left", fontsize=6.2)
    ax_c.set_title("999 residual-label permutations", loc="left", pad=5, fontsize=7.5)
    figure_panel_tag(fig, 0.015, 0.488, "c")

    q19 = _read("SourceData/base_table_19.csv")
    names = {
        "碳": "Carbon",
        "至少两域综合": "Composite (≥2)",
        "完整三域综合": "All 3 domains",
        "金属": "Metals",
        "pH偏离": "pH deviation",
        "仅TOC": "TOC",
        "仅非负TOC": "TOC (≥0)",
        "原pH": "Raw pH",
    }
    targets = list(dict.fromkeys(q19["目标"]))
    ax_d.axvline(0, color=NPG["slate"], ls="--", lw=0.65)
    for yr, dy in [(2023, -0.14), (2024, +0.14)]:
        u = q19.loc[q19["批次"].eq(yr)]
        for i, tg in enumerate(targets):
            r = u.loc[u["目标"].eq(tg)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax_d.plot([r["技能最小"], r["技能最大"]], [i + dy, i + dy], color=YEAR_COL[yr], lw=2.2, solid_capstyle="round")
    ax_d.set_yticks(range(len(targets)))
    ax_d.set_yticklabels([names.get(s, s) for s in targets], fontsize=6.6)
    ax_d.invert_yaxis()
    ax_d.set_xlabel("Skill range vs training-mean", fontsize=7.1)
    ax_d.legend(
        handles=[Line2D([], [], color=YEAR_COL[y], lw=2.2, label=str(y)) for y in (2023, 2024)],
        loc="lower left",
        fontsize=6.3,
    )
    ax_d.set_title("Domain-specific holdout skill", loc="left", pad=5, fontsize=7.5)
    figure_panel_tag(fig, 0.495, 0.488, "d")

    return export_figure(fig, OUT_SUPP, "Supplementary_Figure_3")


def build_s4() -> dict:
    apply_nc_rcparams()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 152.0 * MM_TO_IN))
    ax_a = fig.add_axes([0.105, 0.605, 0.350, 0.305])
    ax_b = fig.add_axes([0.545, 0.605, 0.350, 0.305])
    cax = fig.add_axes([0.912, 0.605, 0.015, 0.305])
    ax_c = fig.add_axes([0.105, 0.145, 0.365, 0.310])
    ax_d = fig.add_axes([0.575, 0.145, 0.385, 0.310])

    rs = _legacy("ranking_sensitivity")
    rs = rs.loc[np.isclose(rs["lambda"], 0.25) & rs.analysis_type.eq("observed")]
    im_ref = None
    for ax, yr, lt, tx in [(ax_a, 2023, "a", 0.015), (ax_b, 2024, "b", 0.480)]:
        q = rs.loc[rs.sampling_year.eq(yr)].pivot(index="window_half_width_m", columns="rain_window_days", values="top20_jaccard")
        im_ref = annotated_matrix(
            ax,
            q.to_numpy(float),
            [str(int(x)) for x in q.columns],
            [str(int(v * 2)) for v in q.index],
            cmap=SEQ_MATRIX,
            vmin=0.40,
            vmax=1.00,
            fmt=".2f",
            fontsize=6.5,
        )
        ax.set_xlabel("Antecedent rainfall window (days)", fontsize=7.0)
        if yr == 2023:
            ax.set_ylabel("Square-window width (m)", fontsize=7.0)
        ax.set_title(f"Scale & rainfall sensitivity ({yr})", loc="left", pad=5, fontsize=7.5)
        figure_panel_tag(fig, tx, 0.948, lt)

    cb = fig.colorbar(im_ref, cax=cax, ticks=[0.4, 0.6, 0.8, 1.0])
    cb.ax.tick_params(labelsize=6.2)
    cb.outline.set_linewidth(0.45)
    cb.set_label("Top-20% Jaccard", fontsize=6.6)

    dc = _legacy("direct_chemistry_benchmarks")
    dc = dc.loc[np.isclose(dc.lam, 0.25) & dc.rule_a.eq("I_C") & dc.rule_b.eq("I_R")]
    for yr, mk in [(2023, "o"), (2024, "s")]:
        q = dc.loc[dc.sampling_year.eq(yr)].sort_values("budget")
        ax_c.plot(100 * q["budget"], q["jaccard"], marker=mk, c=YEAR_COL[yr], ms=4.0, mec="white", mew=0.4, lw=1.4, label=str(yr))
    ax_c.set_ylim(0.80, 1.03)
    ax_c.set_xlabel("Priority-set budget (%)", fontsize=7.1)
    ax_c.set_ylabel(r"Jaccard of $I_C$ and $I_R$", fontsize=7.1)
    ax_c.legend(loc="lower right", fontsize=6.4)
    ax_c.set_title("Direct vs residual chemistry lists", loc="left", pad=5, fontsize=7.5)
    figure_panel_tag(fig, 0.015, 0.490, "c")

    fw = _legacy("forward_screening_2023_to_2024")
    fw = fw.loc[fw.endpoint.eq("composite2") & np.isclose(fw.lam, 0.25)]
    for rule, lab, col, mk in [
        ("S_visible", "Visible V", NPG["slate"], "s"),
        ("C_2023", "Chemistry C", NPG["teal"], "D"),
        ("I_C_2023", "Direct I_C", NPG["navy"], "^"),
        ("I_R_2023", "Residual I_R", NPG["coral"], "o"),
    ]:
        q = fw.loc[fw.rule.eq(rule)].sort_values("budget")
        ax_d.plot(q["k"], q["hits"], marker=mk, c=col, ms=3.8, mec="white", mew=0.35, lw=1.35, label=lab)
    qr = fw.loc[fw.rule.eq("S_visible")].sort_values("budget")
    ax_d.plot(qr["k"], qr["random_expected_hits"], color="#94A3B8", ls="--", lw=1.0, label="Random expectation")
    ax_d.set_ylim(0.85, 4.78)
    ax_d.set_yticks([1, 2, 3, 4])
    ax_d.set_xlabel("Selected sites among 42 shared sites (n)", fontsize=7.1)
    ax_d.set_ylabel("2024 elevated sites recovered (n)", fontsize=7.1)
    ax_d.legend(loc="upper left", fontsize=6.0, ncol=2, columnspacing=0.8)
    ax_d.set_title("2023 forward screening of 2024 peaks", loc="left", pad=5, fontsize=7.5)
    figure_panel_tag(fig, 0.495, 0.490, "d")

    return export_figure(fig, OUT_SUPP, "Supplementary_Figure_4")


def build_s5() -> dict:
    apply_nc_rcparams()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 142.0 * MM_TO_IN))
    t = _legacy("ranking_three_rules_summary")
    pairs = [("traditional", "visible"), ("traditional", "integrated"), ("visible", "integrated")]
    p_labs = [r"$D$ vs $V$", r"$D$ vs $I_R$", r"$V$ vs $I_R$"]

    rects_top = [[0.105, 0.590, 0.365, 0.315], [0.580, 0.590, 0.365, 0.315]]
    rects_bot = [[0.105, 0.115, 0.365, 0.315], [0.580, 0.115, 0.365, 0.315]]
    for j, yr in enumerate([2023, 2024]):
        q = t.loc[t.sampling_year.eq(yr)]
        ax1 = fig.add_axes(rects_top[j])
        vals = [q.loc[q.rule_a.eq(x) & q.rule_b.eq(z), "top20_jaccard"].iloc[0] for x, z in pairs]
        ax1.bar(range(3), vals, width=0.56, color=[NPG["slate"], NPG["navy"], NPG["coral"]])
        ax1.set_xticks(range(3))
        ax1.set_xticklabels(p_labs)
        ax1.set_ylim(0, 1.08)
        ax1.set_ylabel("Top-20% Jaccard similarity", fontsize=7.1)
        for i, v in enumerate(vals):
            ax1.text(i, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=6.6)
        ax1.set_title(f"Priority-set overlap ({yr})", loc="left", pad=5, fontsize=7.6)
        figure_panel_tag(fig, 0.015 if j == 0 else 0.495, 0.946, "ab"[j])

        ax2 = fig.add_axes(rects_bot[j])
        r1 = q.loc[q.rule_a.eq("traditional") & q.rule_b.eq("visible")].iloc[0]
        r2 = q.loc[q.rule_a.eq("traditional") & q.rule_b.eq("integrated")].iloc[0]
        pvals = np.array([r1.population_coverage_rule_a, r1.population_coverage_rule_b, r2.population_coverage_rule_b]) * 100.0
        ax2.bar(range(3), pvals, width=0.56, color=[NPG["slate"], NPG["teal"], NPG["coral"]])
        ax2.set_xticks(range(3))
        ax2.set_xticklabels([r"$D$", r"$V$", r"$I_R$"])
        ax2.set_ylim(0, max(pvals) * 1.24)
        ax2.set_ylabel("Unique population grid share (%)", fontsize=7.1)
        for i, v in enumerate(pvals):
            ax2.text(i, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.6)
        ax2.set_title(f"Population-grid representation ({yr})", loc="left", pad=5, fontsize=7.6)
        figure_panel_tag(fig, 0.015 if j == 0 else 0.495, 0.472, "cd"[j])

    return export_figure(fig, OUT_SUPP, "Supplementary_Figure_5")


def build_s6() -> dict:
    apply_nc_rcparams()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 154.0 * MM_TO_IN))
    t = _legacy("point_scores_typology_repaired")
    types = [
        ("hidden_drainage_pollution_priority", "Drainage audit", NPG["coral"]),
        ("blue_network_treatment_maintenance", "Blue-network audit", NPG["teal"]),
        ("grey_infrastructure_supplement", "Infrastructure audit", NPG["navy"]),
        ("source_investigation_priority", "Source investigation", NPG["umber"]),
        ("other_combinations_pending_assessment", "Other combinations", "#94A3B8"),
    ]

    for j, yr in enumerate([2023, 2024]):
        ax = fig.add_axes([0.075 + j * 0.475, 0.615, 0.425, 0.285])
        draw_chengdu_water(ax, color="#94A3B8", lw=0.22, alpha=0.58, zorder=1)
        q = t.loc[t.sampling_year.eq(yr)]
        ax.scatter(q["longitude"], q["latitude"], c="#E2E8F0", s=6, lw=0, zorder=2)
        for key, lab, col in types:
            sub = q.loc[q.planning_typology.eq(key)]
            ax.scatter(sub["longitude"], sub["latitude"], c=col, s=14, edgecolors="white", lw=0.3, label=lab, zorder=3)
        style_chengdu_map(ax, show_ylabel=(j == 0))
        ax.set_title(f"Audit classes ({yr})", loc="left", pad=5, fontsize=7.6)
        figure_panel_tag(fig, 0.015 if j == 0 else 0.495, 0.945, "ab"[j])
        if j == 1:
            fig.legend(
                *ax.get_legend_handles_labels(),
                loc="upper center",
                bbox_to_anchor=(0.51, 0.560),
                ncol=5,
                fontsize=6.2,
                columnspacing=0.8,
                handletextpad=0.25,
            )

    ax_c = fig.add_axes([0.125, 0.115, 0.345, 0.345])
    for j, yr in enumerate([2023, 2024]):
        q = t.loc[t.sampling_year.eq(yr), "planning_typology"]
        ax_c.barh(
            np.arange(5) + (j - 0.5) * 0.34,
            [(q == key).sum() for key, _, _ in types],
            height=0.32,
            color=YEAR_COL[yr],
            label=str(yr),
        )
    ax_c.set_yticks(range(5))
    ax_c.set_yticklabels(["Drainage", "Blue net.", "Infrastr.", "Source", "Other"], fontsize=6.8)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("Classified sites (n)", fontsize=7.1)
    ax_c.legend(loc="upper right", fontsize=6.4)
    ax_c.set_title("Sites by audit category", loc="left", pad=5, fontsize=7.6)
    figure_panel_tag(fig, 0.015, 0.495, "c")

    ax_d = fig.add_axes([0.555, 0.105, 0.415, 0.355])
    _npg_workflow(
        ax_d,
        [
            ("1. Spatial prescreening", "Compute drainage D and blue-green K windows", NPG["teal"]),
            ("2. Chemical residual audit", "Evaluate composite target C and holdout residual R", NPG["coral"]),
            ("3. Task classification", "Assign median-threshold infrastructure & source tasks", NPG["navy"]),
            ("4. Directed-road routing", "Sequence closed-loop visits on archived OSM roads", NPG["slate"]),
        ],
    )
    ax_d.set_title("Field audit implementation workflow", loc="left", pad=5, fontsize=7.6)
    figure_panel_tag(fig, 0.505, 0.495, "d")

    return export_figure(fig, OUT_SUPP, "Supplementary_Figure_6")


def build_s7() -> dict:
    apply_nc_rcparams()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 154.0 * MM_TO_IN))
    z = np.load(PLOT_DATA_DIR / "SourceData/historical_road_display_paths.npz")

    for j, yr in enumerate([2023, 2024]):
        ax = fig.add_axes([0.075 + j * 0.475, 0.595, 0.425, 0.295])
        draw_chengdu_water(ax, color="#A8C2D1", lw=0.20, alpha=0.5, zorder=1)
        ax.add_collection(LineCollection(load_osm_segments("road"), colors="#E2E8F0", lw=0.14, alpha=0.6, rasterized=True, zorder=1))
        for key, col, lw, lab in [
            ("full", "#94A3B8", 0.45, "Full 245"),
            ("top20", YEAR_COL[yr], 0.85, "Prescreening (49)"),
            ("edge", NPG["coral"], 1.15, "Combined audit"),
        ]:
            xy, off = z[f"{yr}_{key}_xy"], z[f"{yr}_{key}_offsets"]
            ax.add_collection(LineCollection([xy[x:b] for x, b in zip(off[:-1], off[1:])], colors=col, lw=lw, zorder=3, label=lab))
        style_chengdu_map(ax, show_ylabel=(j == 0))
        ax.legend(loc="upper left", fontsize=6.0, handlelength=1.2, labelspacing=0.2, frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.9)
        ax.set_title(f"Archived OSM road routes ({yr})", loc="left", pad=5, fontsize=7.6)
        figure_panel_tag(fig, 0.015 if j == 0 else 0.495, 0.945, "ab"[j])

    # Panel c: Read verified numbers directly from Source Data.zip [Panel c]!
    s7_txt = SOURCE_DATA_ZIP.read_text(encoding="utf-8")
    sec_c = s7_txt[s7_txt.index("[Panel c]"):s7_txt.index("[Panel d]")].strip().splitlines()[1:]
    df_c = pd.read_csv(io.StringIO("\n".join(sec_c)), sep="\t")
    vals_c = df_c["distance_km"].to_numpy(float)

    ax_c = fig.add_axes([0.105, 0.130, 0.365, 0.335])
    ax_c.bar(range(5), vals_c, width=0.58, color=[NPG["slate"], YEAR_COL[2023], YEAR_COL[2024], NPG["coral"], NPG["salmon"]])
    ax_c.set_xticks(range(5))
    ax_c.set_xticklabels(["245\nBoth", "49\n2023", "49\n2024", "55\n2023", "53\n2024"], fontsize=6.5)
    ax_c.set_ylim(0, 1650)
    ax_c.set_xlabel("Sites visited and campaign", fontsize=7.1)
    ax_c.set_ylabel("Closed-road route distance (km)", fontsize=7.1)
    for i, v in enumerate(vals_c):
        ax_c.text(i, v + 28, f"{v:.0f}", ha="center", fontsize=6.4)
    ax_c.set_title("Closed-road route lengths", loc="left", pad=5, fontsize=7.6)
    figure_panel_tag(fig, 0.015, 0.500, "c")

    ax_d = fig.add_axes([0.595, 0.130, 0.375, 0.335])
    fr = _read("BaseReplay/full_frame_route_comparisons.csv")
    q = fr.loc[fr.control.eq("random")].reset_index(drop=True)
    for i, r in enumerate(q.itertuples()):
        ax_d.plot([r.control_p05_km, r.control_p95_km], [i, i], color="#CBD5E1", lw=3.0, solid_capstyle="round")
        ax_d.scatter(r.control_mean_km, i, c=NPG["slate"], s=26, zorder=3)
        ax_d.scatter(r.route_km, i, c=NPG["coral"], marker="D", s=34, edgecolors="white", lw=0.45, zorder=4)
    ax_d.set_yticks(range(len(q)))
    ax_d.set_yticklabels([f"{r.year} (n = {r.n})" for r in q.itertuples()], fontsize=6.6)
    ax_d.set_ylim(len(q) - 0.45, -0.55)
    ax_d.set_xlim(400, 830)
    ax_d.set_xlabel("Closed-road route distance (km)", fontsize=7.1)
    ax_d.set_title("Equal-count routes vs random (5–95%)", loc="left", pad=5, fontsize=7.5)
    fig.legend(
        handles=[
            Line2D([], [], color="#CBD5E1", lw=3.0, label="Random 5–95% range"),
            Line2D([], [], color=NPG["slate"], marker="o", ls="none", ms=4.5, label="Random mean"),
            Line2D([], [], color=NPG["coral"], marker="D", ls="none", ms=5.0, label="Study route"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.76, 0.012),
        ncol=3,
        fontsize=6.2,
        columnspacing=0.8,
    )
    figure_panel_tag(fig, 0.505, 0.500, "d")

    return export_figure(fig, OUT_SUPP, "Supplementary_Figure_7")


def build_s8() -> dict:
    apply_nc_rcparams()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 154.0 * MM_TO_IN))
    ax_a = fig.add_axes([0.065, 0.585, 0.415, 0.335])
    ax_b = fig.add_axes([0.575, 0.600, 0.390, 0.310])
    ax_c = fig.add_axes([0.105, 0.130, 0.365, 0.335])
    ax_d = fig.add_axes([0.595, 0.130, 0.370, 0.335])

    _npg_workflow(
        ax_a,
        [
            ("1. Training calibration", "Estimate spatial & error distributions on 3 blocks", NPG["navy"]),
            ("2. Withheld evaluation", "Hide chemistry on remaining 3 evaluation blocks", NPG["slate"]),
            ("3. Boundary + route audit", "Select 20% budget near top-20% threshold + route", NPG["coral"]),
            ("4. Reference recovery", "Score recovered sites against complete V + 0.25R list", NPG["teal"]),
        ],
    )
    ax_a.set_title("Priority-boundary replay protocol", loc="left", pad=5, fontsize=7.6)
    figure_panel_tag(fig, 0.015, 0.950, "a")

    t = _read("BaseReplay/base15_existing_strategy_summary.csv")
    t = t.loc[t.kind.eq("spatial")]
    init = _read("BaseReplay/base15_baseline_summary.csv")
    ms = ["initial", "edge_only", "edge_route", "random", "spatial_stratified"]
    for j, yr in enumerate([2023, 2024]):
        vals = [init.loc[init.kind.eq("spatial") & init.year.eq(yr), "recovery"].iloc[0]] + [
            t.loc[t.year.eq(yr) & t.method.eq(m), "recovery"].iloc[0] for m in ms[1:]
        ]
        ax_b.bar(np.arange(5) + (j - 0.5) * 0.34, np.array(vals) * 100.0, width=0.32, color=YEAR_COL[yr], label=str(yr))
    ax_b.set_ylim(75, 104)
    ax_b.set_ylabel("Reference-list recovery (%)", fontsize=7.1)
    ax_b.set_xticks(range(5))
    ax_b.set_xticklabels(["Initial", "Boundary", "Boundary\n+ route", "Random", "Stratified"], fontsize=6.3)
    ax_b.legend(loc="upper right", fontsize=6.3, ncol=2)
    ax_b.set_title("Priority recovery at 20% audit budget", loc="left", pad=5, fontsize=7.5)
    figure_panel_tag(fig, 0.495, 0.950, "b")

    cm = _read("BaseReplay/case_means.csv")
    cm = cm.loc[cm.kind.eq("spatial") & cm.target.eq("residual") & np.isclose(cm.budget_fraction, 0.2) & cm.method.eq("edge_route")]
    rng = np.random.default_rng(7)
    for i, yr in enumerate([2023, 2024]):
        q = cm.loc[cm.year.eq(yr), "audit_reduction_vs_full"].to_numpy(float) * 100.0
        ax_c.scatter(i + rng.uniform(-0.12, 0.12, len(q)), q, c=YEAR_COL[yr], s=12, alpha=0.55, lw=0)
        ax_c.plot([i - 0.20, i + 0.20], [q.mean(), q.mean()], color=NPG["coral"], lw=1.8)
        ax_c.text(i, q.max() + 1.2, f"Mean: {q.mean():.1f}%", ha="center", fontsize=6.5, fontweight="semibold", color=NPG["coral_dark"])
    ax_c.set_xlim(-0.5, 1.5)
    ax_c.set_ylim(min(50, ax_c.get_ylim()[0]), ax_c.get_ylim()[1] + 5)
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(["2023 (60 splits)", "2024 (60 splits)"])
    ax_c.set_ylabel("Audit road reduction vs full split (%)", fontsize=7.1)
    ax_c.set_title("Audit-route reduction across 60 splits", loc="left", pad=5, fontsize=7.5)
    figure_panel_tag(fig, 0.015, 0.500, "c")

    rr = _read("BaseReplay/regional_route_comparisons.csv")
    qr = rr.loc[rr.frame.eq("river_length_uniform") & rr.scenario.eq("spatial_plus_retrospective_audit")].reset_index(drop=True)
    for i, r in enumerate(qr.itertuples()):
        ax_d.plot([r.random_p05_km, r.random_p95_km], [i, i], color="#CBD5E1", lw=3.0, solid_capstyle="round")
        ax_d.scatter(r.random_mean_km, i, c=NPG["slate"], s=28, zorder=3)
        ax_d.scatter(r.model_km, i, c=NPG["coral"], marker="D", s=36, edgecolors="white", lw=0.45, zorder=4)
    ax_d.set_yticks([0, 1])
    ax_d.set_yticklabels([f"{r.year} (n = {r.n})" for r in qr.itertuples()], fontsize=6.7)
    ax_d.set_ylim(1.5, -0.5)
    ax_d.set_xlabel("Closed-road route distance (km)", fontsize=7.1)
    ax_d.set_title("Regional waterway random comparison", loc="left", pad=5, fontsize=7.5)
    fig.legend(
        handles=[
            Line2D([], [], color="#CBD5E1", lw=3.0, label="Random 5–95% range"),
            Line2D([], [], color=NPG["slate"], marker="o", ls="none", ms=4.5, label="Random mean"),
            Line2D([], [], color=NPG["coral"], marker="D", ls="none", ms=5.0, label="Combined audit"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.76, 0.012),
        ncol=3,
        fontsize=6.2,
        columnspacing=0.8,
    )
    figure_panel_tag(fig, 0.505, 0.500, "d")

    return export_figure(fig, OUT_SUPP, "Supplementary_Figure_8")


def build_s9() -> dict:
    apply_nc_rcparams()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 152.0 * MM_TO_IN))
    feat = _legacy("fluorescence_site_year_features")
    raw = _legacy("fluorescence_peak_audit")
    summ = _legacy("fluorescence_cross_batch_summary")
    inc = _legacy("fluorescence_incremental_validation")

    ax_a = fig.add_axes([0.105, 0.600, 0.355, 0.310])
    ax_b = fig.add_axes([0.575, 0.600, 0.385, 0.310])
    ax_c = fig.add_axes([0.130, 0.140, 0.335, 0.310])
    ax_d = fig.add_axes([0.575, 0.140, 0.385, 0.310])

    arrays = [feat.loc[feat.sampling_year.eq(y), "eem_raw_slot_records"].dropna() for y in (2023, 2024)]
    bp = ax_a.boxplot(
        arrays,
        patch_artist=True,
        widths=0.45,
        flierprops={"marker": ".", "markersize": 3.5, "markeredgecolor": NPG["slate"], "alpha": 0.75},
        medianprops={"color": "white", "lw": 1.2},
    )
    for patch, yr in zip(bp["boxes"], (2023, 2024)):
        patch.set_facecolor(YEAR_COL[yr])
        patch.set_edgecolor("#334155")
        patch.set_linewidth(0.55)
    ax_a.set_xticks([1, 2])
    ax_a.set_xticklabels(["2023", "2024"])
    ax_a.set_ylabel("Nonempty fluorescence slots per site", fontsize=7.1)
    ax_a.set_title("Archived EEM slots per site", loc="left", pad=5, fontsize=7.6)
    figure_panel_tag(fig, 0.015, 0.948, "a")

    for yr in (2023, 2024):
        q = raw.loc[raw.sampling_year.eq(yr) & raw.numeric_pair.eq(1)]
        ax_b.scatter(q["ex"], q["em"], c=YEAR_COL[yr], s=10, alpha=0.55, lw=0, label=f"{yr} (n = {len(q)})")
    ax_b.plot([200, 800], [200, 800], color=NPG["slate"], lw=0.65, ls="--")
    ax_b.set_xlabel("Excitation wavelength (nm)", fontsize=7.1)
    ax_b.set_ylabel("Emission wavelength (nm)", fontsize=7.1)
    ax_b.legend(loc="lower right", fontsize=6.2)
    ins = ax_b.inset_axes([0.48, 0.44, 0.49, 0.50])
    for yr in (2023, 2024):
        q = raw.loc[raw.sampling_year.eq(yr) & raw.numeric_pair.eq(1)]
        ins.scatter(q["ex"], q["em"], c=YEAR_COL[yr], s=6, alpha=0.6, lw=0)
    ins.plot([220, 450], [220, 450], color=NPG["slate"], lw=0.5, ls="--")
    ins.set_xlim(210, 460)
    ins.set_ylim(210, 810)
    ins.set_xticks([250, 450])
    ins.set_yticks([250, 750])
    ins.tick_params(labelsize=6.0, length=1.8, pad=1.2)
    ins.set_title("Scan range", fontsize=6.1, pad=2)
    ax_b.set_title("All 480 numerical EX–EM pairs", loc="left", pad=5, fontsize=7.6)
    figure_panel_tag(fig, 0.495, 0.948, "b")

    keys = ["unique_matched_sites", "out_of_range_peak_records", "near_boundary_peak_records", "range_screened_em_not_above_ex"]
    for j, yr in enumerate([2023, 2024]):
        r = summ.loc[summ.sampling_year.eq(yr)].iloc[0]
        ax_c.barh(np.arange(4) + (j - 0.5) * 0.34, [r[k] for k in keys], height=0.32, color=YEAR_COL[yr], label=str(yr))
    ax_c.set_yticks(range(4))
    ax_c.set_yticklabels(["Matched sites", "Out of range", "Near boundary", "EM ≤ EX"], fontsize=6.7)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("Record or site count", fontsize=7.1)
    ax_c.legend(loc="upper right", fontsize=6.3)
    ax_c.set_title("Coverage and spectral quality flags", loc="left", pad=5, fontsize=7.5)
    figure_panel_tag(fig, 0.015, 0.488, "c")

    models = ["baseline_spatial", "baseline_plus_availability", "baseline_plus_labels", "baseline_plus_numeric", "baseline_plus_eem", "eem_only"]
    ax_d.axhline(0, color=NPG["slate"], lw=0.7, ls="--")
    for yr, mk in [(2023, "o"), (2024, "s")]:
        q = inc.loc[inc.sampling_year.eq(yr)].set_index("model").loc[models]
        ax_d.plot(range(6), q["r2_pooled"], marker=mk, c=YEAR_COL[yr], ms=4.2, mec="white", mew=0.4, lw=1.35, label=str(yr))
    ax_d.set_xticks(range(6))
    ax_d.set_xticklabels(["Spatial", "+Avail", "+Labels", "+Numeric", "+All", "EEM only"], rotation=25, ha="right", fontsize=6.4)
    ax_d.set_ylabel(r"Pooled held-out $R^2$", fontsize=7.1)
    ax_d.legend(loc="lower left", fontsize=6.3)
    ax_d.set_title("Incremental predictive comparison", loc="left", pad=5, fontsize=7.5)
    figure_panel_tag(fig, 0.495, 0.488, "d")

    return export_figure(fig, OUT_SUPP, "Supplementary_Figure_9")


def build_s10() -> dict:
    apply_nc_rcparams()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 150.0 * MM_TO_IN))
    ax_a = fig.add_axes([0.215, 0.145, 0.320, 0.765])
    ax_b = fig.add_axes([0.565, 0.145, 0.320, 0.765])
    cax = fig.add_axes([0.905, 0.250, 0.016, 0.560])

    t = _legacy("fluorescence_pairwise_associations")
    features = [
        "eem_numeric_pair_count", "eem_all_ex_median", "eem_all_em_median", "eem_all_gap_median",
        "eem_all_ex_iqr", "eem_all_em_iqr", "eem_label_fraction", "eem_humic_like_fraction",
        "eem_fulvic_like_fraction", "eem_microbial_like_fraction", "eem_protein_like_fraction",
        "eem_other_labeled_fraction", "eem_label_family_entropy",
    ]
    labs = [
        "Numeric pairs", "Median EX", "Median EM", "Median EM–EX",
        "IQR EX", "IQR EM", "Labeled fraction", "Humic-like",
        "Fulvic-like", "Microbial-like", "Protein-like", "Other labeled", "Label entropy",
    ]
    targets = ["chemical_signal_raw", "z_metal_burden_raw", "z_carbon_domain", "z_ph_deviation"]

    cmap = DIV_NPG.copy()
    cmap.set_bad("#E2E8F0")
    im_ref = None

    for ax, yr, lt, tx in [(ax_a, 2023, "a", 0.020), (ax_b, 2024, "b", 0.535)]:
        q = t.loc[t.sampling_year.eq(yr)].set_index(["feature", "target"])
        m = np.array([[q.loc[(ft, tg), "spearman_rho"] for tg in targets] for ft in features], dtype=float)
        im_ref = ax.imshow(np.ma.masked_invalid(m), cmap=cmap, vmin=-1.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(4))
        ax.set_xticklabels(["Composite", "Metals", "Carbon", "pH"], rotation=22, ha="right", fontsize=6.7)
        ax.set_yticks(range(13))
        ax.set_yticklabels(labs if yr == 2023 else [""] * 13, fontsize=6.7)
        ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 13, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=0.8)
        ax.tick_params(which="minor", length=0)
        for sp in ("top", "right", "left", "bottom"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_linewidth(0.5)
            ax.spines[sp].set_color("#CBD5E1")

        for i, ft in enumerate(features):
            for j, tg in enumerate(targets):
                r = q.loc[(ft, tg)]
                if pd.notna(r.spearman_rho):
                    col_txt = "white" if abs(r.spearman_rho) > 0.58 else "#0F172A"
                    ax.text(
                        j,
                        i,
                        f"{r.spearman_rho:+.2f}\n(n={int(r.n_observed_pairs)})",
                        ha="center",
                        va="center",
                        fontsize=6.0,
                        color=col_txt,
                        linespacing=1.05,
                    )
                else:
                    # Distinct hatched gray cell for NA (never confused with rho=0!)
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#E2E8F0", edgecolor="white", hatch="///", lw=0.4))
                    ax.text(j, i, "NA", ha="center", va="center", fontsize=6.2, fontweight="semibold", color="#475569",
                            bbox={"facecolor": "#E2E8F0", "edgecolor": "none", "pad": 0.6})
        ax.set_title(f"Spearman ρ & paired n ({yr})", loc="left", pad=5, fontsize=7.6)
        figure_panel_tag(fig, tx, 0.952, lt)

    cb = fig.colorbar(im_ref, cax=cax, ticks=[-1.0, -0.5, 0.0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=6.3)
    cb.outline.set_linewidth(0.45)
    cb.set_label("Spearman correlation ρ (NA = inestimable)", fontsize=6.7)

    return export_figure(fig, OUT_SUPP, "Supplementary_Figure_10")


def build_s14() -> dict:
    apply_nc_rcparams()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 150.0 * MM_TO_IN))
    ax_a = fig.add_axes([0.135, 0.600, 0.335, 0.310])
    ax_b = fig.add_axes([0.585, 0.600, 0.375, 0.310])
    ax_c = fig.add_axes([0.135, 0.135, 0.335, 0.310])
    ax_d = fig.add_axes([0.585, 0.135, 0.375, 0.310])

    t = _read("UQResults/synthetic_comparisons.csv")
    s_labs = ["Near matched", "Short range", "Long range", "Regional shift", "High noise"]

    for i, s in enumerate(SCENS):
        v = t.loc[t.scenario.eq(s) & t.budget.isin([200, 400]), "expected_mse_reduction_pct"]
        ax_a.plot([v.min(), v.max()], [i, i], color="#94A3B8", lw=1.8, solid_capstyle="round")
        ax_a.scatter(v.mean(), i, c=SCEN_COL[s], s=34, edgecolors="white", lw=0.45, zorder=3)
    ax_a.set_yticks(range(5))
    ax_a.set_yticklabels(s_labs, fontsize=6.7)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("Expected MSE reduction (%, k ≥ 200)", fontsize=7.0)
    ax_a.set_title("Large-scale Gaussian range & mean", loc="left", pad=5, fontsize=7.5)
    figure_panel_tag(fig, 0.015, 0.948, "a")

    ax_b.plot([-3, 55], [-3, 55], color=NPG["slate"], ls="--", lw=0.75)
    for s, lab in zip(SCENS, s_labs):
        d = t.loc[t.scenario.eq(s)]
        ax_b.scatter(d["expected_mse_reduction_pct"], d["simulated_mse_reduction_pct"], c=SCEN_COL[s], s=18, edgecolors="white", lw=0.3, label=lab)
    ax_b.set_xlabel("Analytical expected MSE reduction (%)", fontsize=7.0)
    ax_b.set_ylabel("256-realization MSE reduction (%)", fontsize=7.0)
    ax_b.legend(loc="upper left", fontsize=6.0, labelspacing=0.22)
    ax_b.set_title("Analytical vs finite-simulation agreement", loc="left", pad=5, fontsize=7.5)
    figure_panel_tag(fig, 0.495, 0.948, "b")

    for i, s in enumerate(SCENS):
        r = t.loc[t.scenario.eq(s) & t.bank.eq(0) & t.candidate_pool_size.eq(16000) & t.budget.eq(400)].iloc[0]
        ax_c.plot([r.simulated_reduction_MC95_low, r.simulated_reduction_MC95_high], [i, i], color=SCEN_COL[s], lw=2.0)
        ax_c.scatter(r.simulated_mse_reduction_pct, i, c=SCEN_COL[s], s=30, edgecolors="white", lw=0.45, zorder=3)
    ax_c.set_yticks(range(5))
    ax_c.set_yticklabels(s_labs, fontsize=6.7)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("Simulated MSE reduction (%)", fontsize=7.0)
    ax_c.text(0.96, 0.08, "Bank 0 · N = 16,000\nk = 400 (95% MC CI)", transform=ax_c.transAxes, ha="right", va="bottom", fontsize=6.1, color="#334155")
    ax_c.set_title("Paired 95% Monte Carlo intervals", loc="left", pad=5, fontsize=7.5)
    figure_panel_tag(fig, 0.015, 0.488, "c")

    rng = np.random.default_rng(14)
    ax_d.axhline(0, color=NPG["slate"], ls="--", lw=0.75)
    for i, s in enumerate(SCENS):
        q = t.loc[t.scenario.eq(s)]
        dev = q["simulated_mse_reduction_pct"] - q["expected_mse_reduction_pct"]
        ax_d.scatter(i + rng.uniform(-0.14, 0.14, len(q)), dev, c=SCEN_COL[s], s=15, alpha=0.8, edgecolors="white", lw=0.25)
    ax_d.set_xticks(range(5))
    ax_d.set_xticklabels(["Matched", "Short", "Long", "Shift", "Noise"], fontsize=6.6)
    ax_d.set_ylabel("Simulated − analytical (pp)", fontsize=7.0)
    ax_d.set_title("Finite-simulation deviation across 90 cases", loc="left", pad=5, fontsize=7.5)
    figure_panel_tag(fig, 0.495, 0.488, "d")

    return export_figure(fig, OUT_SUPP, "Supplementary_Figure_14")


def build_all_remaining_supp() -> list[dict]:
    return [
        build_s2(),
        build_s3(),
        build_s4(),
        build_s5(),
        build_s6(),
        build_s7(),
        build_s8(),
        build_s9(),
        build_s10(),
        build_s14(),
    ]


if __name__ == "__main__":
    build_all_remaining_supp()
