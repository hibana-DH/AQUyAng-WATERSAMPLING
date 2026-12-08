"""Supplementary Figure 17: Monthly nitrate-N priority-list recovery in Hong Kong (NPG Classic unified style)."""
from __future__ import annotations

import calendar
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from nc_style import DOUBLE_COL_IN, MM_TO_IN, NPG, OUT_SUPP, PKG_ROOT, apply_nc_rcparams, export_figure, figure_panel_tag

HK_ROOT = PKG_ROOT / "Hong_Kong_Validation"
HK_PKG_COPY = HK_ROOT

STYLE_HK = {
    "boundary_route": ("Boundary + route", NPG["coral"], "o", "-"),
    "boundary_only": ("Boundary only", NPG["umber"], "s", "--"),
    "random": ("Random", NPG["periwinkle"], "D", "--"),
    "coverage_route": ("Coverage + route", NPG["slate"], "^", "-."),
    "maximin": ("Spatial maximin", NPG["teal"], "v", ":"),
    "history": ("History only", "#1E293B", "x", ":"),
}


def _hk_results_dir() -> Path:
    if (HK_PKG_COPY / "06_results").exists():
        return HK_PKG_COPY / "06_results"
    return HK_ROOT / "06_results"


def _guide(ax: plt.Axes, axis: str = "y") -> None:
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#E2E8F0", linewidth=0.55, linestyle="-")


def _line(ax: plt.Axes, frame: pd.DataFrame, x: str, y: str, policy: str) -> None:
    name, color, marker, linestyle = STYLE_HK[policy]
    g = frame.loc[frame["policy"].eq(policy)].sort_values(x)
    is_hero = policy == "boundary_route"
    mfc = color if is_hero else ("white" if marker != "x" else color)
    ax.plot(
        g[x],
        g[y],
        label=name,
        color=color,
        linestyle=linestyle,
        marker=marker,
        linewidth=1.50 if is_hero else 1.05,
        markersize=4.2 if is_hero else 3.8,
        markerfacecolor=mfc,
        markeredgewidth=0.85,
        zorder=5 if is_hero else 3,
    )


def build_s17() -> dict:
    apply_nc_rcparams()
    res_dir = _hk_results_dir()
    monthly = pd.read_csv(res_dir / "priority/monthly_metrics.csv")
    summary = pd.read_csv(res_dir / "priority/summary.csv")
    actual_schedule = pd.read_csv(res_dir / "calendar/monthly_metrics.csv")

    a = monthly.query("scenario == 'primary' and budget_pct == 20").copy()
    a["recovery_pct"] = 100.0 * a["recall"]
    b = summary.loc[summary["scenario"].eq("primary")].copy()
    b["recovery_pct"] = 100.0 * b["mean_recall"]
    c = b.query("budget_pct == 20 and policy != 'history'").copy()
    d = a[["month", "policy", "recall"]].merge(
        actual_schedule[["month", "policy", "recall"]],
        on=["month", "policy"],
        suffixes=("_month", "_visit_day"),
        validate="one_to_one",
    )

    # Save derived panel source CSVs inside 04_派生绘图数据_Derived_Data/Hong_Kong_Validation
    hk_derived = PKG_ROOT / "RenderedFigures" / "data" / "Hong_Kong_Validation"
    hk_derived.mkdir(parents=True, exist_ok=True)
    for tbl, nm in [
        (a, "Supplementary_Figure_17_panel_a_monthly_recovery.csv"),
        (b, "Supplementary_Figure_17_panel_b_budget_recovery.csv"),
        (c, "Supplementary_Figure_17_panel_c_route_and_recovery.csv"),
        (d, "Supplementary_Figure_17_panel_d_visit_schedule.csv"),
    ]:
        tbl.to_csv(hk_derived / nm, index=False, float_format="%.12g", lineterminator="\n")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 152.0 * MM_TO_IN))
    ax_a = fig.add_axes([0.100, 0.595, 0.380, 0.315])
    ax_b = fig.add_axes([0.585, 0.595, 0.380, 0.315])
    ax_c = fig.add_axes([0.100, 0.165, 0.380, 0.310])
    ax_d = fig.add_axes([0.615, 0.195, 0.350, 0.280])

    # Panel a: Monthly priority-list recovery (2025, 17 audits of 81 stations)
    _guide(ax_a, "y")
    for m in ("history", "random", "boundary_route"):
        _line(ax_a, a, "month", "recovery_pct", m)
    ax_a.set_xlim(0.7, 12.3)
    ax_a.set_ylim(59, 103)
    ax_a.set_yticks([60, 70, 80, 90, 100])
    ax_a.set_xticks([1, 3, 5, 7, 9, 11])
    ax_a.set_xticklabels([calendar.month_abbr[i] for i in (1, 3, 5, 7, 9, 11)])
    ax_a.set_xlabel("2025 sampling month", fontsize=7.1)
    ax_a.set_ylabel("Reference stations recovered (%)", fontsize=7.1)
    ax_a.set_title("Monthly priority-list recovery (17 audits)", loc="left", pad=5, fontsize=7.6)
    figure_panel_tag(fig, 0.015, 0.952, "a")

    # Panel b: Effect of audit budget (10%, 20%, 30% -> 9, 17, 25 stations)
    _guide(ax_b, "y")
    methods = ["boundary_route", "boundary_only", "random", "coverage_route", "maximin", "history"]
    for m in reversed(methods):
        _line(ax_b, b, "budget_pct", "recovery_pct", m)
    ax_b.set_xlim(8.5, 31.5)
    ax_b.set_xticks([10, 20, 30])
    ax_b.set_ylim(78.5, 97.5)
    ax_b.set_yticks([80, 85, 90, 95])
    ax_b.set_xlabel("Nominal audit budget (%)", fontsize=7.1)
    ax_b.set_ylabel("Mean recovery (%)", fontsize=7.1)
    ax_b.set_title("Effect of audit budget (9, 17, 25 stations)", loc="left", pad=5, fontsize=7.6)
    figure_panel_tag(fig, 0.495, 0.952, "b")

    # Panel c: Geographic route proxy vs mean recovery at 20% budget
    _guide(ax_c, "y")
    for row in c.itertuples():
        _, col, mk, _ = STYLE_HK[row.policy]
        is_hero = row.policy == "boundary_route"
        ax_c.scatter(
            row.mean_route_km,
            row.recovery_pct,
            marker=mk,
            s=36 if is_hero else 30,
            edgecolors=col,
            facecolors=col if is_hero else "white",
            lw=1.1,
            zorder=4 if is_hero else 3,
        )
    ax_c.set_xlim(48, 150)
    ax_c.set_xticks([60, 80, 100, 120, 140])
    ax_c.set_ylim(78.8, 96.2)
    ax_c.set_yticks([80, 85, 90, 95])
    ax_c.set_xlabel("Mean closed-route proxy (km)", fontsize=7.1)
    ax_c.set_ylabel("Mean recovery (%)", fontsize=7.1)
    ax_c.set_title("Geographic route and recovery (20% budget)", loc="left", pad=5, fontsize=7.6)
    figure_panel_tag(fig, 0.015, 0.515, "c")

    # Panel d: Effect of fixed historical visit schedule vs flexible monthly pool
    _guide(ax_d, "x")
    order = ["boundary_route", "boundary_only", "random", "coverage_route", "maximin", "history"]
    short_names = [STYLE_HK[k][0] for k in order]
    for idx, m in enumerate(order):
        g = d.loc[d["policy"].eq(m)]
        col = STYLE_HK[m][1]
        free = 100.0 * g["recall_month"].mean()
        fixed = 100.0 * g["recall_visit_day"].mean()
        ax_d.plot([free, fixed], [idx, idx], color=col, lw=1.15, zorder=2)
        ax_d.scatter(free, idx, s=30, marker="o", facecolors="white", edgecolors=col, lw=1.05, zorder=3)
        ax_d.scatter(fixed, idx, s=24, marker="D", facecolors=col, edgecolors="white", lw=0.45, zorder=4)
    ax_d.set_yticks(range(len(order)))
    ax_d.set_yticklabels(short_names, fontsize=6.7)
    ax_d.set_ylim(len(order) - 0.55, -0.55)
    ax_d.set_xlim(78.8, 95.5)
    ax_d.set_xticks([80, 85, 90, 95])
    ax_d.tick_params(axis="y", length=0, pad=3)
    ax_d.set_xlabel("Mean recovery (%)", fontsize=7.1)
    ax_d.set_title("Effect of a fixed visit schedule", loc="left", pad=5, fontsize=7.6)
    ax_d.legend(
        handles=[
            Line2D([], [], marker="o", ls="none", mfc="white", mec="#334155", mew=0.9, ms=4.6, label="Flexible month"),
            Line2D([], [], marker="D", ls="none", mfc="#334155", mec="white", mew=0.4, ms=4.6, label="Fixed visit days"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.50, -0.22),
        ncol=2,
        fontsize=6.3,
        handletextpad=0.3,
        columnspacing=1.0,
    )
    figure_panel_tag(fig, 0.495, 0.515, "d")

    # Shared bottom legend across all 6 policies
    handles, labels = ax_b.get_legend_handles_labels()
    lookup = dict(zip(labels, handles))
    fig.legend(
        [lookup[STYLE_HK[m][0]] for m in methods],
        [STYLE_HK[m][0] for m in methods],
        loc="lower center",
        bbox_to_anchor=(0.50, 0.012),
        ncol=3,
        fontsize=6.6,
        handlelength=2.2,
        columnspacing=1.8,
        handletextpad=0.5,
        labelspacing=0.35,
    )

    return export_figure(fig, OUT_SUPP, "Supplementary_Figure_17")


if __name__ == "__main__":
    build_s17()
