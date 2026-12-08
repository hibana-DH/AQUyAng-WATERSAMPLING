"""Figure 5: Historical monitoring baseline, hidden chemical heterogeneity, and priority shifts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch, Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.stats import gaussian_kde

from nc_style import (
    COHORT_COL,
    DIV_NPG,
    DOUBLE_COL_IN,
    MM_TO_IN,
    NPG,
    OUT_MAIN,
    PLOT_DATA_DIR,
    add_scalebar,
    apply_nc_rcparams,
    draw_chengdu_water,
    export_figure,
    figure_panel_tag,
    style_chengdu_map,
)


def build_fig5() -> dict:
    apply_nc_rcparams()

    pts = pd.read_csv(PLOT_DATA_DIR / "OriginalProcessed/point_planning_scores.csv")
    mst = pd.read_csv(PLOT_DATA_DIR / "OriginalProcessed/unified_site_year_master.csv")
    land = np.load(PLOT_DATA_DIR / "SourceData/worldcover_overview_classes.npz")

    # High-contrast Nature cartographic WorldCover palette (vivid green vs urban built-up separation)
    palette = np.tile(to_rgb("#F7F6F0"), (256, 1))
    lc_spec = {
        10: ("Trees", "#4A8B57"),     # Deep botanical forest green (strong mountain/canopy contrast)
        20: ("Shrub", "#7FA96A"),     # Medium olive-green
        30: ("Grass", "#A6CA76"),     # Crisp bright meadow green
        40: ("Cropland", "#F0EBC9"),  # Light warm wheat (separates cleanly from green canopy & urban)
        50: ("Built-up", "#D8D6D9"),  # Crisp cool urban gray (highlights Chengdu urban footprint)
        60: ("Bare", "#D2BC9E"),      # Warm sand
        80: ("Water", "#58A4C2"),     # Clear cartographic water blue
        90: ("Wetland", "#64B08A"),   # Fresh riparian marsh green
    }
    for k, (_, col) in lc_spec.items():
        palette[k] = to_rgb(col)
    land_rgb = palette[land["classes"]]

    # Cohort table for 245 unique historical sites
    piv = mst.pivot(index="spatial_point_id", columns="sampling_year", values="chemical_observed").fillna(0)
    uniq = mst.drop_duplicates("spatial_point_id").set_index("spatial_point_id").loc[piv.index]
    cohort_masks = [
        ("unobs", (piv[2023].eq(0) & piv[2024].eq(0)), "Spatial only (115)", 9, 0.78, 3),
        ("y2023", (piv[2023].eq(1) & piv[2024].eq(0)), "2023 only (45)", 15, 0.92, 4),
        ("y2024", (piv[2023].eq(0) & piv[2024].eq(1)), "2024 only (43)", 15, 0.92, 5),
        ("both", (piv[2023].eq(1) & piv[2024].eq(1)), "Both years (42)", 19, 0.96, 6),
    ]

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 162.0 * MM_TO_IN))

    # -----------------------------------------------------------------------
    # Panel a: Chengdu regional land cover + 245 sites by sampling cohort
    # -----------------------------------------------------------------------
    ax_a = fig.add_axes([0.065, 0.655, 0.365, 0.255])
    ax_a.imshow(land_rgb, extent=land["extent"], origin="upper", aspect="auto", rasterized=True, zorder=0)
    draw_chengdu_water(ax_a, color="#3A7E9E", lw=0.26, alpha=0.78, zorder=2)
    for key, mask, _, sz, alp, zo in cohort_masks:
        sub = uniq.loc[mask]
        ax_a.scatter(
            sub["longitude"],
            sub["latitude"],
            s=sz * 0.82,
            c=COHORT_COL[key],
            edgecolors="white" if key != "unobs" else "#475569",
            linewidths=0.40,
            alpha=alp,
            zorder=zo,
        )
    # Dashed urban-core zoom rectangle
    zx0, zx1, zy0, zy1 = 103.80, 104.22, 30.49, 30.85
    ax_a.add_patch(
        Rectangle(
            (zx0, zy0),
            zx1 - zx0,
            zy1 - zy0,
            fill=False,
            edgecolor="#0F172A",
            linewidth=0.85,
            linestyle="--",
            zorder=8,
        )
    )
    style_chengdu_map(ax_a, xlim=(103.0, 105.02), ylim=(30.0, 31.0))
    add_scalebar(ax_a, 25, lat_ref=30.5, x_frac=0.05, y_frac=0.08, fontsize=6.2)
    ax_a.set_title("Chengdu region: 245 historical sites", loc="left", pad=5, fontsize=7.8, color="#0F172A")
    figure_panel_tag(fig, 0.014, 0.952, "a")

    # Compact land-cover key directly under panel a
    lc_present = [k for k in (10, 30, 40, 50, 60, 80, 90) if k in np.unique(land["classes"])]
    lc_handles = [Patch(facecolor=lc_spec[k][1], edgecolor="#94A3B8", lw=0.35, label=lc_spec[k][0]) for k in lc_present]
    fig.legend(
        handles=lc_handles,
        loc="upper left",
        bbox_to_anchor=(0.055, 0.625),
        ncol=4,
        fontsize=6.3,
        handlelength=0.85,
        handletextpad=0.3,
        columnspacing=0.65,
        labelspacing=0.22,
    )

    # -----------------------------------------------------------------------
    # Panel b: Urban-core zoom + site cohort donut
    # -----------------------------------------------------------------------
    ax_b = fig.add_axes([0.455, 0.655, 0.178, 0.255])
    ax_b.imshow(land_rgb, extent=land["extent"], origin="upper", aspect="auto", rasterized=True, zorder=0)
    draw_chengdu_water(ax_b, color="#3A7E9E", lw=0.38, alpha=0.80, zorder=2)
    for key, mask, _, sz, alp, zo in cohort_masks:
        sub = uniq.loc[mask]
        ax_b.scatter(
            sub["longitude"],
            sub["latitude"],
            s=sz * 1.18,
            c=COHORT_COL[key],
            edgecolors="white" if key != "unobs" else "#475569",
            linewidths=0.48,
            alpha=alp,
            zorder=zo,
        )
    style_chengdu_map(
        ax_b,
        xlim=(zx0, zx1),
        ylim=(zy0, zy1),
        xticks=(103.85, 104.05, 104.20),
        yticks=(30.5, 30.65, 30.8),
        show_xlabel=True,
        show_ylabel=False,
    )
    ax_b.tick_params(axis="x", labelsize=6.0)
    add_scalebar(ax_b, 10, lat_ref=30.67, x_frac=0.06, y_frac=0.06, fontsize=6.0)
    ax_b.set_title("Metropolitan core", loc="left", pad=5, fontsize=7.8, color="#0F172A")
    figure_panel_tag(fig, 0.436, 0.952, "b")

    # Subtle leader lines connecting zoom box in a to panel b
    for y_corner in (zy1, zy0):
        con = ConnectionPatch(
            xyA=(zx1, y_corner),
            coordsA=ax_a.transData,
            xyB=(zx0, y_corner),
            coordsB=ax_b.transData,
            color="#64748B",
            lw=0.55,
            ls=":",
            zorder=9,
        )
        fig.add_artist(con)

    # Compact cohort donut + legend directly below panel b
    ax_donut = fig.add_axes([0.440, 0.520, 0.088, 0.105])
    counts = [42, 45, 43, 115]
    dcols = [COHORT_COL["both"], COHORT_COL["y2023"], COHORT_COL["y2024"], COHORT_COL["unobs"]]
    ax_donut.pie(
        counts,
        colors=dcols,
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 0.6},
    )
    ax_donut.text(0, 0, "n = 245", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#0F172A")
    ax_donut.set_aspect("equal")

    cohort_handles = [
        Line2D([0], [0], marker="o", ls="none", ms=4.2, mfc=COHORT_COL["both"], mec="white", mew=0.35, label="Both years (42)"),
        Line2D([0], [0], marker="o", ls="none", ms=4.2, mfc=COHORT_COL["y2023"], mec="white", mew=0.35, label="2023 only (45)"),
        Line2D([0], [0], marker="o", ls="none", ms=4.2, mfc=COHORT_COL["y2024"], mec="white", mew=0.35, label="2024 only (43)"),
        Line2D([0], [0], marker="o", ls="none", ms=3.8, mfc=COHORT_COL["unobs"], mec="#475569", mew=0.3, label="Spatial only (115)"),
    ]
    fig.legend(
        handles=cohort_handles,
        loc="center left",
        bbox_to_anchor=(0.522, 0.573),
        ncol=1,
        fontsize=6.3,
        handletextpad=0.25,
        labelspacing=0.24,
    )

    # -----------------------------------------------------------------------
    # Panel c: Spatial vs chemical contrast (2024) + marginal density strips
    # -----------------------------------------------------------------------
    ax_c = fig.add_axes([0.708, 0.585, 0.205, 0.285])
    ax_cx = fig.add_axes([0.708, 0.876, 0.205, 0.036], sharex=ax_c)
    ax_cy = fig.add_axes([0.917, 0.585, 0.025, 0.285], sharey=ax_c)

    sub24 = pts.loc[pts.sampling_year.eq(2024)]
    ok24 = sub24.chemical_observed.eq(1)
    un24 = sub24.loc[~ok24]
    ob24 = sub24.loc[ok24].sort_values("chemical_signal_residual", key=lambda s: s.abs())

    ax_c.axhline(0, color="#CBD5E1", lw=0.5, ls="--", zorder=0)
    ax_c.axvline(0, color="#CBD5E1", lw=0.5, ls="--", zorder=0)
    ax_c.scatter(
        un24["drainage_demand_score"],
        un24["visible_blue_capacity_score"],
        c="#CBD5E1",
        s=9,
        alpha=0.65,
        lw=0,
        zorder=1,
        label="Unobserved (160)",
    )
    sc = ax_c.scatter(
        ob24["drainage_demand_score"],
        ob24["visible_blue_capacity_score"],
        c=ob24["chemical_signal_residual"],
        cmap=DIV_NPG,  # Positive chemical excess = NPG Coral Red (#E64B35), negative = NPG Navy (#3C5488)
        vmin=-2.0,
        vmax=2.0,
        s=22,
        edgecolors="white",
        linewidths=0.35,
        zorder=3,
    )
    # Highlight P0096 extreme positive residual
    p96 = ob24.loc[ob24.spatial_point_id.eq("P0096")].iloc[0]
    ax_c.scatter(
        [p96.drainage_demand_score],
        [p96.visible_blue_capacity_score],
        s=42,
        facecolors="none",
        edgecolors=NPG["coral_dark"],
        linewidths=0.95,
        zorder=5,
    )
    ax_c.annotate(
        f"P0096 (R = +{p96.chemical_signal_residual:.2f})",
        xy=(p96.drainage_demand_score, p96.visible_blue_capacity_score),
        xytext=(0.18, 1.56),
        fontsize=6.3,
        fontweight="semibold",
        color=NPG["coral_dark"],
        arrowprops={"arrowstyle": "->", "color": NPG["coral_dark"], "lw": 0.65, "connectionstyle": "arc3,rad=-0.18"},
        zorder=6,
    )
    ax_c.set_xlim(-0.85, 1.25)
    ax_c.set_ylim(-0.55, 1.78)
    ax_c.set_xlabel("Drainage-demand proxy D (unitless)", fontsize=7.2)
    ax_c.set_ylabel("Visible-capacity proxy K (unitless)", fontsize=7.2)

    # Marginal KDEs comparing observed vs unobserved spatial footprints
    xs = np.linspace(-0.85, 1.25, 180)
    ys = np.linspace(-0.55, 1.78, 180)
    for arr, col, fill_a in [
        (un24["drainage_demand_score"].dropna(), NPG["slate"], 0.18),
        (ob24["drainage_demand_score"].dropna(), NPG["coral"], 0.24),
    ]:
        kde = gaussian_kde(arr)(xs)
        ax_cx.fill_between(xs, 0, kde, color=col, alpha=fill_a, lw=0)
        ax_cx.plot(xs, kde, color=col, lw=0.75)
    ax_cx.axis("off")
    ax_cx.set_title("Spatial vs chemical contrast (2024)", loc="left", pad=4, fontsize=7.8, color="#0F172A")
    figure_panel_tag(fig, 0.654, 0.952, "c")

    for arr, col, fill_a in [
        (un24["visible_blue_capacity_score"].dropna(), NPG["slate"], 0.18),
        (ob24["visible_blue_capacity_score"].dropna(), NPG["coral"], 0.24),
    ]:
        kde = gaussian_kde(arr)(ys)
        ax_cy.fill_betweenx(ys, 0, kde, color=col, alpha=fill_a, lw=0)
        ax_cy.plot(kde, ys, color=col, lw=0.75)
    ax_cy.axis("off")

    # Clean horizontal colorbar tucked directly below panel c
    cax_c = fig.add_axes([0.708, 0.506, 0.205, 0.014])
    cb = fig.colorbar(sc, cax=cax_c, orientation="horizontal", ticks=[-2, -1, 0, 1, 2])
    cb.ax.tick_params(labelsize=6.3, length=2, pad=1.5)
    cb.outline.set_linewidth(0.45)
    cb.set_label("Chemical residual R (standardized units)", fontsize=6.6, labelpad=2)

    # -----------------------------------------------------------------------
    # Panels d & e: Zoomed Top-20% Priority Boundary (2023 & 2024) + full overview inset
    # -----------------------------------------------------------------------
    specs = [
        ("d", 2023, 18, 87, [0.082, 0.115, 0.388, 0.315], 0.014),
        ("e", 2024, 17, 85, [0.578, 0.115, 0.388, 0.315], 0.512),
    ]
    zoom_max = 44.5

    for letter, yr, k, n_tot, rect, tag_x in specs:
        ax = fig.add_axes(rect)
        sub = pts.loc[pts.sampling_year.eq(yr) & pts.chemical_observed.eq(1)].copy()
        x = sub["priority_rank_visible_common"].to_numpy(float)
        y = sub["priority_rank_integrated_common"].to_numpy(float)
        ids = sub["spatial_point_id"].to_numpy(str)

        # Decision quadrant subtle shading (strictly from NPG swatch)
        ax.add_patch(Rectangle((0, 0), k + 0.5, k + 0.5, facecolor=NPG["slate_pale"], edgecolor="none", zorder=0))
        ax.add_patch(Rectangle((k + 0.5, 0), zoom_max - (k + 0.5), k + 0.5, facecolor=NPG["coral_pale"], edgecolor="none", zorder=0))
        ax.add_patch(Rectangle((0, k + 0.5), k + 0.5, zoom_max - (k + 0.5), facecolor=NPG["navy_pale"], edgecolor="none", zorder=0))

        ax.plot([0, zoom_max], [0, zoom_max], ls="--", color="#94A3B8", lw=0.65, zorder=1)
        ax.axvline(k + 0.5, color=NPG["slate_dark"], lw=0.7, ls="-", zorder=2)
        ax.axhline(k + 0.5, color=NPG["slate_dark"], lw=0.7, ls="-", zorder=2)

        m_out = (x > k) & (y > k)
        m_ret = (x <= k) & (y <= k)
        m_ent = (x > k) & (y <= k)
        m_lev = (x <= k) & (y > k)

        # Subtle vertical shift connectors for Entering (Coral) and Leaving (Navy) sites
        for mask, col in [(m_ent, NPG["coral"]), (m_lev, NPG["navy"])]:
            for xi, yi in zip(x[mask], y[mask]):
                ax.plot([xi, xi], [xi, yi], color=col, lw=0.65, ls=":", alpha=0.82, zorder=2)

        ax.scatter(x[m_out], y[m_out], s=14, c="#CBD5E1", edgecolors="white", lw=0.25, zorder=3, label="Outside top 20%")
        ax.scatter(x[m_ret], y[m_ret], s=20, c=NPG["slate"], edgecolors="white", lw=0.35, zorder=4, label="Retained")
        ax.scatter(x[m_ent], y[m_ent], s=36, c=NPG["coral"], marker="^", edgecolors="white", lw=0.45, zorder=5, label="Entering top 20%")
        ax.scatter(x[m_lev], y[m_lev], s=36, c=NPG["navy"], marker="v", edgecolors="white", lw=0.45, zorder=5, label="Leaving top 20%")

        # Clean, collision-free direct labels on Entering/Leaving sites
        if yr == 2023:
            label_offsets = {
                "P0096": (26.5, 4.8),
                "P0216": (36.5, 10.5),
                "P0247": (37.5, 16.5),
                "P0210": (12.0, 36.5),
                "P0099": (11.5, 28.0),
                "P0218": (5.0, 22.0),
            }
        else:
            label_offsets = {
                "P0096": (36.5, 8.5),
                "P0013": (24.5, 6.0),
                "P0063": (12.0, 31.5),
                "P0173": (5.0, 22.5),
            }

        for mask, col in [(m_ent, NPG["coral_dark"]), (m_lev, NPG["navy_dark"])]:
            for xi, yi, sid in zip(x[mask], y[mask], ids[mask]):
                tx, ty = label_offsets[sid]
                txt = f"{sid} ({int(xi)}→{int(yi)})" if sid in ("P0096", "P0210") else sid
                ax.annotate(
                    txt,
                    xy=(xi, yi),
                    xytext=(tx, ty),
                    fontsize=6.1,
                    color=col,
                    fontweight="semibold" if sid == "P0096" else "regular",
                    ha="center",
                    va="center",
                    arrowprops={"arrowstyle": "-", "color": col, "lw": 0.45, "alpha": 0.75},
                    zorder=6,
                )

        n_ret, n_ent, n_lev = int(m_ret.sum()), int(m_ent.sum()), int(m_lev.sum())
        ax.text(
            1.4,
            k - 2.6,
            f"Retained: {n_ret}/{k}",
            ha="right",
            va="center",
            fontsize=6.5,
            fontweight="semibold",
            color="#1E293B",
            bbox={"facecolor": "white", "edgecolor": "#CBD5E1", "lw": 0.4, "alpha": 0.9, "pad": 1.4},
            zorder=6,
        )
        ax.text(
            0.03,
            0.94,
            f"Entering (+{n_ent})",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.4,
            fontweight="semibold",
            color=NPG["coral_dark"],
        )
        ax.text(
            0.97,
            0.04,
            f"Leaving (−{n_lev})",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.4,
            fontweight="semibold",
            color=NPG["navy_dark"],
        )

        ax.set_xlim(zoom_max, 0)
        ax.set_ylim(zoom_max, 0)
        ax.set_xticks([40, 30, 20, 10, 1])
        ax.set_yticks([40, 30, 20, 10, 1])
        ax.set_xlabel("Visible-proxy rank (1 = highest priority)", fontsize=7.2)
        if letter == "d":
            ax.set_ylabel("Chemistry-integrated rank (1 = highest)", fontsize=7.2)
        ax.set_title(f"Top-20% boundary shifts, {yr} (n = {n_tot}, threshold = {k})", loc="left", pad=5, fontsize=7.8, color="#0F172A")
        figure_panel_tag(fig, tag_x, 0.458, letter)

        # Full-range overview inset docked cleanly in lower-left (unoccupied corner)
        ins = inset_axes(ax, width="30%", height="32%", loc="lower left", borderpad=0.95)
        ins.patch.set_facecolor("white")
        ins.patch.set_alpha(0.96)
        ins.scatter(x[m_out], y[m_out], s=3.0, c="#CBD5E1", lw=0)
        ins.scatter(x[m_ret], y[m_ret], s=3.5, c=NPG["slate"], lw=0)
        ins.scatter(x[m_ent], y[m_ent], s=6.5, c=NPG["coral"], marker="^", lw=0)
        ins.scatter(x[m_lev], y[m_lev], s=6.5, c=NPG["navy"], marker="v", lw=0)
        ins.plot([0, 90], [0, 90], ls="--", color="#94A3B8", lw=0.45)
        ins.add_patch(Rectangle((0, 0), zoom_max, zoom_max, fill=False, ec="#0F172A", lw=0.55, ls="--"))
        ins.set_xlim(90, 0)
        ins.set_ylim(90, 0)
        ins.set_xticks([])
        ins.set_yticks([])
        for sp in ("top", "right", "left", "bottom"):
            ins.spines[sp].set_visible(True)
            ins.spines[sp].set_linewidth(0.45)
            ins.spines[sp].set_color("#64748B")
        ins.set_title("Full ranks (1–" + str(n_tot) + ")", fontsize=6.0, pad=2.0, color="#475569")

    # Shared bottom legend for panels d & e
    rank_handles = [
        Line2D([0], [0], marker="o", ls="none", ms=4.5, mfc=NPG["slate"], mec="white", mew=0.35, label="Retained in top 20%"),
        Line2D([0], [0], marker="^", ls="none", ms=5.5, mfc=NPG["coral"], mec="white", mew=0.35, label="Entering top 20%"),
        Line2D([0], [0], marker="v", ls="none", ms=5.5, mfc=NPG["navy"], mec="white", mew=0.35, label="Leaving top 20%"),
        Line2D([0], [0], marker="o", ls="none", ms=4.2, mfc="#CBD5E1", mec="white", mew=0.3, label="Outside top 20%"),
    ]
    fig.legend(
        handles=rank_handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.012),
        ncol=4,
        fontsize=6.9,
        columnspacing=1.2,
        handletextpad=0.35,
    )

    return export_figure(
        fig,
        OUT_MAIN,
        "Figure_5",
        meta={
            "description": "Historical monitoring baseline, metropolitan core zoom, chemical residuals, and top-20% priority boundary shifts.",
            "sources": [
                "OriginalProcessed/point_planning_scores.csv",
                "OriginalProcessed/unified_site_year_master.csv",
                "SourceData/worldcover_overview_classes.npz",
                "SourceData/osm_display_geometries.npz",
            ],
        },
    )


if __name__ == "__main__":
    build_fig5()
