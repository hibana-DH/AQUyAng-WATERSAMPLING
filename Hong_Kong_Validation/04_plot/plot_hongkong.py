"""Supplementary Fig. 17 and the underlying panel tables, from saved analysis outputs."""
from __future__ import annotations

import calendar
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIG = ROOT / "06_results", ROOT / "05_figures"
SOURCE = FIG / "source_data"
STEM = "Hong_Kong_external_validation"

# A quantitative four-panel figure. At 180 mm wide the main panel shows monthly
# list recovery. B tests budgets, C shows route trade-offs and D shows the distinct
# scheduling penalty when visits must be selected in their historical order.
STYLE = {
    "boundary_route": ("Boundary + route", "#C34435", "o", "-"),
    "boundary_only": ("Boundary only", "#80402F", "s", "--"),
    "random": ("Random", "#586B78", "D", "--"),
    "history": ("History only", "#333333", "x", ":"),
    "coverage_route": ("Coverage + route", "#38589A", "^", "-."),
    "maximin": ("Spatial maximin", "#157E7E", "v", ":"),
}


def setup():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9, "axes.titleweight": "bold",
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .65,
        "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "xtick.major.width": .65, "ytick.major.width": .65,
        "xtick.major.size": 2.6, "ytick.major.size": 2.6, "legend.frameon": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "HK-EPD-2025",
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def guide(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color="#DCE1E3", linewidth=.55, linestyle="-")


def panel(fig, ax, letter, title):
    ax.set_title(title, loc="left", pad=8, fontsize=8.8)
    pos = ax.get_position()
    fig.text(pos.x0-.052, pos.y1+.01, letter, weight="bold", fontsize=10.5)


def line(ax, frame, x, y, policy, label=None):
    name, color, marker, linestyle = STYLE[policy]
    g = frame[frame.policy.eq(policy)].sort_values(x)
    ax.plot(g[x], g[y], label=label or name, color=color, linestyle=linestyle,
            marker=marker, linewidth=1.35 if policy == "boundary_route" else 1.0,
            markersize=4, markerfacecolor="white" if policy != "boundary_route" else color,
            markeredgewidth=.85, zorder=5 if policy == "boundary_route" else 3)


def main():
    setup()
    SOURCE.mkdir(parents=True, exist_ok=True)
    monthly = pd.read_csv(RESULTS / "priority/monthly_metrics.csv")
    summary = pd.read_csv(RESULTS / "priority/summary.csv")
    actual_schedule = pd.read_csv(RESULTS / "calendar/monthly_metrics.csv")
    a = monthly.query("scenario=='primary' and budget_pct==20").copy()
    a["recovery_pct"] = 100*a.recall
    b = summary[summary.scenario.eq("primary")].copy()
    b["recovery_pct"] = 100*b.mean_recall
    c = b.query("budget_pct==20 and policy!='history'").copy()
    d = a[["month", "policy", "recall"]].merge(actual_schedule[["month", "policy", "recall"]],
            on=["month", "policy"], suffixes=("_month", "_visit_day"), validate="one_to_one")
    for table, name in [(a,"a_monthly_recovery"), (b,"b_budget_recovery"), (c,"c_route_and_recovery"),
                        (d,"d_visit_schedule")]:
        table.to_csv(SOURCE / (name+".csv"), index=False, float_format="%.12g", lineterminator="\n")
    fig = plt.figure(figsize=(180/25.4, 146/25.4))
    grid = fig.add_gridspec(2,2,left=.103,right=.976,bottom=.156,top=.933,wspace=.35,hspace=.53,
                            width_ratios=[1.07,1])
    ax_a, ax_b, ax_c, ax_d = [fig.add_subplot(grid[i,j]) for i,j in ((0,0),(0,1),(1,0),(1,1))]
    for ax in (ax_a,ax_b,ax_c):
        guide(ax)
    panel(fig,ax_a,"a","Monthly priority-list recovery")
    for method in ("history","random","boundary_route"):
        line(ax_a,a,"month","recovery_pct",method)
    ax_a.set(xlim=(.7,12.3), ylim=(59,102), yticks=[60,70,80,90,100],
             ylabel="Reference stations recovered (%)", xlabel="2025 sampling month")
    ax_a.set_xticks([1,3,5,7,9,11], [calendar.month_abbr[i] for i in (1,3,5,7,9,11)])
    panel(fig,ax_b,"b","Effect of audit budget")
    methods = ["boundary_route","boundary_only","random","coverage_route","maximin","history"]
    for method in reversed(methods):
        line(ax_b,b,"budget_pct","recovery_pct",method)
    ax_b.set(xlim=(8.5,31.5),xticks=[10,20,30], ylim=(78,98), yticks=[80,85,90,95],
             xlabel="Nominal audit budget (%)",ylabel="Mean recovery (%)")
    panel(fig,ax_c,"c","Geographic route and recovery")
    for row in c.itertuples():
        text, color, marker, _ = STYLE[row.policy]
        ax_c.scatter(row.mean_route_km,row.recovery_pct,marker=marker,s=26,edgecolors=color,
                     facecolors=color if row.policy=="boundary_route" else "white",lw=1.05,zorder=3)
    ax_c.set(xlabel="Mean closed-route proxy (km)",ylabel="Mean recovery (%)",xlim=(48,150),
             xticks=[60,80,100,120,140], ylim=(78.5,96),yticks=[80,85,90,95])
    panel(fig,ax_d,"d","Effect of a fixed visit schedule")
    order = ["boundary_route","boundary_only","random","coverage_route","maximin","history"]
    short_names = [STYLE[key][0] for key in order]
    for i,method in enumerate(order):
        g = d[d.policy.eq(method)]
        color = STYLE[method][1]
        free, fixed = 100*g.recall_month.mean(), 100*g.recall_visit_day.mean()
        ax_d.plot([free,fixed],[i,i], color=color, lw=1.1)
        ax_d.scatter(free,i,s=28,marker="o",facecolors="white",edgecolors=color,lw=1,zorder=3)
        ax_d.scatter(fixed,i,s=19,marker="D",facecolors=color,edgecolors="white",lw=.45,zorder=4)
    ax_d.set_yticks(range(len(order)), short_names)
    ax_d.set_ylim(len(order)-.55,-.5)
    ax_d.set(xlabel="Mean recovery (%)",xlim=(78.8,95.5),xticks=[80,85,90,95])
    ax_d.tick_params(axis="y",length=0,pad=3)
    guide(ax_d,"x")
    for marker,fill,lab in [("o","white","Flexible month"),("D","#3C4145","Fixed visit days")]:
        ax_d.scatter([],[],marker=marker,facecolors=fill,edgecolors="#3C4145",s=18,label=lab,lw=.8)
    ax_d.legend(loc="upper center", bbox_to_anchor=(.51,-.19),ncol=2,fontsize=6.7,
                handlelength=1.2,columnspacing=1.1,handletextpad=.3,borderaxespad=0)
    # The common legend codes all audit-policy markers, including the scatter panel.
    handles,labels = ax_b.get_legend_handles_labels()
    lookup = dict(zip(labels,handles))
    fig.legend([lookup[STYLE[m][0]] for m in methods],[STYLE[m][0] for m in methods],
               loc="lower center",bbox_to_anchor=(.52,.008),ncol=3,fontsize=7.2,
               handlelength=2.4,columnspacing=2.1,handletextpad=.6,labelspacing=.5)
    for ext in ("pdf","svg","png","tiff"):
        options = {}
        if ext=="pdf":
            options["metadata"] = dict(Title="Hong Kong river monitoring validation", CreationDate=None, ModDate=None)
        if ext=="svg":
            options["metadata"] = dict(Title="Hong Kong river monitoring validation", Date=None)
        if ext=="tiff":
            options["pil_kwargs"] = {"compression":"tiff_lzw"}
        fig.savefig(FIG/f"{STEM}.{ext}",dpi=600 if ext=="tiff" else 220,**options)
    plt.close(fig)
    print("Exported four panels, four source tables and four figure formats.")


if __name__ == "__main__":
    main()
