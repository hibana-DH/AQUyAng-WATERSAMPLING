"""Plot Hong Kong's paired monthly endpoints and full-roster audit decisions (Figure 6)."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import nc_style as ns


COVER = "coverage_route"
INFO = "information_coverage_route"
BOUND = "boundary_route"
ONLY = "boundary_only"

COLORS = {
    COVER: ns.NPG["slate"],        # #5A6772 (Coverage + route baseline)
    INFO: ns.NPG["coral"],         # #E64B35 (Information + coverage + route)
    BOUND: ns.NPG["navy"],         # #3C5488 (Boundary + route)
    ONLY: ns.NPG["teal"],          # #00A087 (Boundary only)
    "random": ns.NPG["periwinkle"],# #8491B4 (Random)
    "history": "#94A3B8",          # Soft neutral slate (History, 0 visits)
}
MARKS = {COVER: "s", INFO: "D", BOUND: "o", ONLY: "^"}


def _paired_panel(
    ax: plt.Axes,
    monthly: pd.DataFrame,
    metric: str,
    factor: float,
    ylabel: str,
    decimals: int,
    highlight_span: tuple[float, float],
    highlight_color: str,
    callout_text: str,
    callout_xy: tuple[float, float],
    callout_ha: str,
    callout_color: str,
    hist_label_fmt: str,
    hist_x: float,
    hist_ha: str,
    hist_y_va: str,
    ylim: tuple[float, float],
) -> None:
    policies = [COVER, INFO, BOUND, ONLY]
    frame = monthly.pivot(index="month", columns="policy", values=metric)[policies] * factor
    hist_series = monthly.loc[monthly.policy.eq("history"), metric] * factor
    hist_mean = float(hist_series.mean())

    ax.axvspan(highlight_span[0], highlight_span[1], color=highlight_color, alpha=0.85, zorder=0)
    ax.axhline(hist_mean, color=COLORS["history"], ls="--", lw=0.85, zorder=1)
    y_span = ylim[1] - ylim[0]
    if hist_y_va == "center":
        y_off = 0.0
    elif hist_y_va == "bottom":
        y_off = 0.015 * y_span
    else:
        y_off = -0.018 * y_span
    ax.text(
        hist_x,
        hist_mean + y_off,
        hist_label_fmt.format(hist_mean),
        fontsize=5.9,
        color="#475569",
        ha=hist_ha,
        va=hist_y_va,
        clip_on=False,
        zorder=5,
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
    )

    ax.plot(range(4), frame.to_numpy().T, color="#CBD5E1", lw=0.72, alpha=0.82, zorder=2)

    labels = ["Coverage\n+ route", "Info + cov.\n+ route", "Boundary\n+ route", "Boundary\nonly"]
    for i, policy in enumerate(policies):
        mean = float(frame[policy].mean())
        se = float(frame[policy].sem())
        ax.errorbar(
            i, mean, yerr=se, fmt="none", ecolor=COLORS[policy],
            elinewidth=1.05, capsize=2.4, capthick=0.85, alpha=0.9, zorder=3,
        )
        ax.scatter(
            i, mean, marker=MARKS[policy], s=40, color=COLORS[policy],
            edgecolor="white", linewidth=0.7, zorder=4,
        )
        ax.text(
            i, 0.965, f"{mean:.{decimals}f}", transform=ax.get_xaxis_transform(),
            ha="center", va="top", color=COLORS[policy], weight="bold", fontsize=7.2,
        )

    ax.text(
        callout_xy[0], callout_xy[1], callout_text, transform=ax.transAxes,
        fontsize=6.0, color=callout_color, ha=callout_ha, va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=callout_color, lw=0.5, alpha=0.92),
        zorder=6,
    )
    ax.set(xticks=range(4), xticklabels=labels, ylabel=ylabel, xlim=(-0.44, 3.44), ylim=ylim)


def plot(data: Path, out: Path) -> None:
    ns.apply_nc_rcparams()

    monthly = pd.read_csv(data / "Hong_Kong_Paired_Endpoints/monthly.csv")
    budgets = data / "Hong_Kong_Budget_Returns"
    schedule = pd.read_csv(budgets / "panel_c_schedule.csv")
    levels = pd.read_csv(budgets / "levels.csv")
    monthly_levels = pd.read_csv(budgets / "monthly_levels.csv")

    fig, axes = plt.subplots(2, 2, figsize=(ns.DOUBLE_COL_IN, 146.0 * ns.MM_TO_IN))
    fig.subplots_adjust(left=0.135, right=0.935, bottom=0.120, top=0.935, wspace=0.40, hspace=0.45)
    a, b, c, d = axes.flat

    for panel, title in zip(axes.flat, [
        "Priority recovery at 13 visits",
        "Prediction at 13 visits",
        "Visit calendar at 17 visits",
        "Recovery as the visit budget grows",
    ]):
        panel.set_axisbelow(True)
        panel.grid(axis="y" if panel is not c else "x", color="#E2E8F0", lw=0.50)
        panel.set_title(title, loc="left", pad=6)

    # Strict figure-coordinate panel letters aligned cleanly across columns
    ns.figure_panel_tag(fig, 0.015, 0.985, "a")
    ns.figure_panel_tag(fig, 0.500, 0.985, "b")
    ns.figure_panel_tag(fig, 0.015, 0.485, "c")
    ns.figure_panel_tag(fig, 0.500, 0.485, "d")

    # --- Panel a: Priority recovery at 13 visits ---
    _paired_panel(
        ax=a,
        monthly=monthly,
        metric="recall",
        factor=100.0,
        ylabel="Eligible top 13 recovered (%)",
        decimals=1,
        highlight_span=(1.58, 3.44),
        highlight_color=ns.NPG["teal_pale"],
        callout_text="Boundary + route:\n+6.9 pp vs Info (12/12 mo)",
        callout_xy=(0.97, 0.13),
        callout_ha="right",
        callout_color=ns.NPG["navy_dark"],
        hist_label_fmt="History: {:.1f}%",
        hist_x=3.38,
        hist_ha="right",
        hist_y_va="top",
        ylim=(62.5, 108.0),
    )

    # --- Panel b: Held-out RMSE at 13 visits ---
    _paired_panel(
        ax=b,
        monthly=monthly,
        metric="rmse_log",
        factor=1.0,
        ylabel="Held-out RMSE (log scale)",
        decimals=3,
        highlight_span=(0.56, 1.44),
        highlight_color=ns.NPG["coral_pale"],
        callout_text="Best for prediction (−3.5% vs Cov., −5.8% vs Bound.)",
        callout_xy=(0.50, 0.075),
        callout_ha="center",
        callout_color=ns.NPG["coral_dark"],
        hist_label_fmt="History\n{:.3f}",
        hist_x=3.49,
        hist_ha="left",
        hist_y_va="center",
        ylim=(0.092, 0.242),
    )

    # --- Panel c: Visit calendar at 17 visits ---
    policies_c = [ONLY, BOUND, COVER, "random", "history"]
    labels_c = ["Boundary only", "Boundary + route", "Coverage + route", "Random", "History (0 visits)"]
    means_c = schedule.groupby("policy")[["recall_month", "recall_visit_day"]].mean().loc[policies_c] * 100.0

    rand_day = float(means_c.loc["random", "recall_visit_day"])
    c.axvline(rand_day, color=COLORS["random"], ls=":", lw=0.85, alpha=0.85, zorder=1)
    c.text(
        rand_day + 0.18, 4.46, f"Random quotas\n({rand_day:.1f}%)",
        fontsize=5.8, color="#524A72", ha="left", va="bottom",
    )

    for y, (policy, row) in enumerate(means_c.iterrows()):
        x_flex = float(row.recall_month)
        x_day = float(row.recall_visit_day)
        col = COLORS[policy]
        shift = x_day - x_flex
        if abs(shift) > 0.5:
            c.annotate(
                "", xy=(x_day, y), xytext=(x_flex, y),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.35, mutation_scale=8, shrinkA=4.5, shrinkB=4.5),
                zorder=3,
            )
        elif abs(shift) > 0.01:
            c.plot([x_flex, x_day], [y, y], color=col, lw=1.2, zorder=3)

        if policy == "history":
            c.scatter(x_flex, y, marker="o", facecolor="white", edgecolor=col, s=46, lw=1.15, zorder=4)
            c.scatter(x_day, y, marker="D", color=col, s=16, zorder=5)
            c.text(x_flex + 0.45, y, f"{x_flex:.1f}%", fontsize=6.1, color="#475569", va="center", ha="left")
        elif policy == "random":
            c.scatter(x_flex, y, marker="o", facecolor="white", edgecolor=col, s=46, lw=1.15, zorder=4)
            c.scatter(x_day, y, marker="D", color=col, s=16, zorder=5)
        else:
            c.scatter(x_flex, y, marker="o", facecolor="white", edgecolor=col, s=44, lw=1.15, zorder=4)
            c.scatter(x_day, y, marker="D", facecolor=col, edgecolor="white", lw=0.45, s=24, zorder=5)

    # Clear, non-overlapping callouts on panel c
    c.text(
        float(means_c.loc[ONLY, "recall_visit_day"]) - 0.45, 0.0,
        f"{means_c.loc[ONLY, 'recall_month']:.1f}→{means_c.loc[ONLY, 'recall_visit_day']:.1f}% (−2.0 pp)",
        fontsize=6.0, color=ns.NPG["teal_dark"], fontweight="bold", ha="right", va="center",
    )
    c.text(
        float(means_c.loc[BOUND, "recall_visit_day"]) + 0.15, 1.38,
        f"{means_c.loc[BOUND, 'recall_month']:.1f}→{means_c.loc[BOUND, 'recall_visit_day']:.1f}% (−7.4 pp; +1.6 vs rand.)",
        fontsize=5.8, color=ns.NPG["navy_dark"], fontweight="bold", ha="left", va="center",
    )
    c.text(
        float(means_c.loc[COVER, "recall_visit_day"]) + 0.45, 2.0,
        f"{means_c.loc[COVER, 'recall_month']:.1f}→{means_c.loc[COVER, 'recall_visit_day']:.1f}% (+3.4 pp)",
        fontsize=6.0, color=ns.NPG["slate_dark"], ha="left", va="center",
    )

    c.set(
        yticks=range(len(labels_c)),
        yticklabels=labels_c,
        ylim=(4.65, -0.65),
        xlim=(78.5, 96.2),
        xticks=[80, 85, 90, 95],
        xlabel="Full-network top 17 recovered (%)",
    )
    handles_c = [
        Line2D([], [], linestyle="", color="#46545D", marker="o", markerfacecolor="white", markeredgewidth=1.1, markersize=5.2),
        Line2D([], [], linestyle="", color="#46545D", marker="D", markerfacecolor="#46545D", markersize=4.5),
    ]
    c.legend(
        handles_c, ["Flexible month", "Visit-day quotas"],
        loc="upper center", bbox_to_anchor=(0.48, -0.20),
        ncol=2, fontsize=6.8, columnspacing=0.9, handletextpad=0.30,
    )

    # --- Panel d: Recovery as the visit budget grows ---
    hist_sites = float(levels.loc[levels.policy.eq("history"), "sites"].iloc[0])
    d.axhline(hist_sites, color=COLORS["history"], ls="--", lw=0.85, zorder=1)
    d.text(
        26.8, hist_sites + 0.08, f"History (0 visits): {hist_sites:.2f}",
        fontsize=5.9, color="#475569", ha="right", va="bottom",
    )

    sem_map = monthly_levels.groupby(["policy", "design_budget"])["recovered"].sem().to_dict()
    for policy, label in [(ONLY, "Boundary only"), (BOUND, "Boundary + route"), (COVER, "Coverage + route")]:
        subset = levels[levels.policy.eq(policy)].sort_values("design_budget")
        vx = subset.visits.to_numpy(float)
        vy = subset.sites.to_numpy(float)
        vse = np.array([float(sem_map[(policy, int(b_val))]) for b_val in subset.design_budget])
        d.errorbar(
            vx, vy, yerr=vse, fmt="none", ecolor=COLORS[policy],
            elinewidth=0.9, capsize=2.2, capthick=0.75, alpha=0.55, zorder=3,
        )
        d.plot(
            vx, vy, marker=MARKS[policy], color=COLORS[policy],
            markersize=4.8, markeredgecolor="white", markeredgewidth=0.55,
            lw=1.55, label=label, zorder=4,
        )

    # Diagonal comparison connecting 17 boundary-only vs 25 coverage+route
    y_only17 = float(levels.loc[levels.policy.eq(ONLY) & levels.design_budget.eq(17), "sites"].iloc[0])
    y_cov25 = float(levels.loc[levels.policy.eq(COVER) & levels.design_budget.eq(25), "sites"].iloc[0])
    d.plot([17.0, 25.0], [y_only17, y_cov25], color=ns.NPG["coral"], ls="--", lw=1.0, zorder=2)

    # Direct point annotations strictly outside every error cap and line
    for v, yv in zip(
        levels.loc[levels.policy.eq(ONLY)].sort_values("design_budget")["visits"],
        levels.loc[levels.policy.eq(ONLY)].sort_values("design_budget")["sites"],
    ):
        d.text(v, yv + 0.36, f"{yv:.2f}", fontsize=6.0, color=ns.NPG["teal_dark"], fontweight="bold", ha="center", va="bottom")

    for v, yv in zip(
        levels.loc[levels.policy.eq(BOUND)].sort_values("design_budget")["visits"],
        levels.loc[levels.policy.eq(BOUND)].sort_values("design_budget")["sites"],
    ):
        if v == 17:
            d.text(17.0, yv - 0.36, f"{yv:.2f}", fontsize=5.9, color=ns.NPG["navy_dark"], ha="center", va="top")
        else:
            d.text(v + (0.25 if v == 9 else 0.0), yv - 0.38, f"{yv:.2f}", fontsize=5.9, color=ns.NPG["navy_dark"], ha="center", va="top")

    for v, yv in zip(
        levels.loc[levels.policy.eq(COVER)].sort_values("design_budget")["visits"],
        levels.loc[levels.policy.eq(COVER)].sort_values("design_budget")["sites"],
    ):
        if v == 17:
            d.text(17.0, yv - 0.54, f"{yv:.2f}", fontsize=5.9, color=ns.NPG["slate_dark"], ha="center", va="top")
        elif v == 25:
            d.text(25.35, yv + 0.38, f"{yv:.2f}", fontsize=6.0, color=ns.NPG["slate_dark"], fontweight="bold", ha="center", va="bottom")

    # Summary callout box placed strictly below the History dashed line in wide-open lower space
    d.text(
        26.85, 12.76,
        "Dashed line: 17 boundary-only (15.92; 88 km)\n> 25 cov. + route (14.58; 111 km; +1.33/mo)",
        fontsize=5.4, color=ns.NPG["coral_dark"], ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc=ns.NPG["coral_pale"], ec=ns.NPG["coral"], lw=0.6, alpha=0.96),
        zorder=6,
    )

    d.set(
        xticks=[9, 17, 25],
        xticklabels=["9\n(10%)", "17\n(20%)", "25\n(30%)"],
        xlim=(6.8, 27.3),
        ylim=(12.22, 17.12),
        yticks=[13, 14, 15, 16, 17],
        xlabel="Monthly visits across 81 stations (roster share)",
        ylabel="Priority stations recovered (of 17)",
    )
    d.legend(
        loc="upper center", bbox_to_anchor=(0.45, -0.20),
        ncol=2, fontsize=6.4, handlelength=1.25, handletextpad=0.30, columnspacing=1.0, labelspacing=0.28,
    )

    out.mkdir(parents=True, exist_ok=True)
    for ext, opts in [
        ("png", {"dpi": 600}),
        ("pdf", {}),
        ("svg", {}),
        ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}}),
    ]:
        fig.savefig(out / f"Figure_6.{ext}", facecolor="white", **opts)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "FigureInputs")
    parser.add_argument("--out", type=Path, default=root / "RenderedFigures")
    args = parser.parse_args()
    plot(args.data, args.out)
