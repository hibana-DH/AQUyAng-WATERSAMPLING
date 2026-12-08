"""Unified Nature Communications visual identity (NPG Classic Palette), cartography helpers, and QA exporter.

Palette: NPG Classic (ggsci::pal_npg) with a neutral slate baseline:
- Primary (Information rule):    #E64B35  (NPG Coral Red)
- Baseline (Coverage + route):   #5A6772  (Cool Slate Gray)
- Gain/cost + route:             #00A087  (NPG Emerald Teal)
- Pointwise variance + route:    #3C5488  (NPG Deep Navy)
- Information + route (no cov):  #7E6148  (NPG Warm Umber)
- Spatial maximin:               #4DBBD5  (NPG Sky Cyan)
- Random:                        #8491B4  (NPG Periwinkle Slate)
- Stratified:                    #B09C85  (NPG Warm Taupe)

Sequential, diverging, plume, cohort and highlight colours
use this palette.
"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

for _env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LightSource
from matplotlib.patches import FancyBboxPatch
from matplotlib.text import Text

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PKG_ROOT = Path(__file__).resolve().parents[1]
PLOT_DATA_DIR = PKG_ROOT / "PlotData"
ALG_DATA_DIR = PKG_ROOT / "Code_Data" / "Data"
DERIVED_DIR = PKG_ROOT / "FigureInputs"
OUT_MAIN = OUT_GA = OUT_SUPP = OUT_SHEETS = PKG_ROOT / "RenderedFigures"

MM_TO_IN = 1.0 / 25.4
DOUBLE_COL_IN = 180.0 * MM_TO_IN  # 7.0866 in
SINGLE_COL_IN = 88.0 * MM_TO_IN   # 3.4646 in

# ---------------------------------------------------------------------------
# Master NPG Color Tokens (Strict Single-Swatch Discipline)
# ---------------------------------------------------------------------------
NPG = {
    "coral": "#E64B35",       # Primary Hero (Information rule)
    "coral_dark": "#B82918",  # Dark Coral text/emphasis
    "coral_pale": "#FDF2F0",  # Soft Coral background tint
    "salmon": "#F39B7F",      # Soft NPG Salmon
    "slate": "#5A6772",       # Coverage + route baseline
    "slate_dark": "#2F3A44",  # Deep neutral text/retained
    "slate_pale": "#F2F4F7",  # Neutral tint
    "teal": "#00A087",        # NPG Emerald Teal
    "teal_dark": "#007360",   # Dark Teal text
    "teal_pale": "#EDF8F6",   # Soft Mint/Teal background tint
    "mint": "#91D1C2",        # NPG Mint Aqua
    "navy": "#3C5488",        # NPG Deep Navy
    "navy_dark": "#22345B",   # Dark Navy text
    "navy_pale": "#EFF3F8",   # Soft Navy tint
    "cyan": "#4DBBD5",        # NPG Sky Cyan
    "periwinkle": "#8491B4",  # NPG Periwinkle Slate
    "umber": "#7E6148",       # NPG Earth Umber
    "umber_pale": "#F6F2EE",  # Soft Umber tint
    "taupe": "#B09C85",       # NPG Warm Taupe
    "crimson": "#DC0000",     # NPG Accent Crimson
}

# ---------------------------------------------------------------------------
# Method Keys, Labels, Colors & Markers
# ---------------------------------------------------------------------------
P = "information_coverage_route"
B = "coverage_route"
GAIN = "coverage_information_per_cost"
POINT = "coverage_point_variance_route"
INFO_ONLY = "information_route"
MAXIMIN = "spatial_maximin"
RAND = "random"
STRAT = "spatial_stratified"

RULES_4 = [P, GAIN, POINT, B]
RULES_5 = [P, GAIN, POINT, B, INFO_ONLY]
EXT_ORDER = [P, B, GAIN, POINT, MAXIMIN, RAND]

METHOD_NAME = {
    P: "Information rule (proposed)",
    B: "Coverage + route",
    GAIN: "Gain/cost + route",
    POINT: "Pointwise variance + route",
    INFO_ONLY: "Information + route (no coverage)",
    MAXIMIN: "Spatial maximin",
    RAND: "Random",
    STRAT: "Stratified",
}

METHOD_SHORT = {
    P: "Information rule",
    B: "Coverage + route",
    GAIN: "Gain/cost + route",
    POINT: "Pointwise variance",
    INFO_ONLY: "Information only",
    MAXIMIN: "Spatial maximin",
    RAND: "Random",
    STRAT: "Stratified",
}

METHOD_COL = {
    P: NPG["coral"],          # #E64B35 (Primary)
    B: NPG["slate"],          # #5A6772 (Coverage baseline)
    GAIN: NPG["teal"],        # #00A087 (Gain/cost + route)
    POINT: NPG["navy"],       # #3C5488 (Pointwise variance)
    INFO_ONLY: NPG["umber"],  # #7E6148 (Information + route, no coverage)
    MAXIMIN: NPG["cyan"],     # #4DBBD5 (Spatial maximin)
    RAND: NPG["periwinkle"],  # #8491B4 (Random)
    STRAT: NPG["cyan"],       # #4DBBD5 (Stratified — never co-plotted with maximin)
}

METHOD_MARKER = {
    P: "o",
    B: "s",
    GAIN: "D",
    POINT: "^",
    INFO_ONLY: "p",
    MAXIMIN: "v",
    RAND: "X",
    STRAT: "P",
}

# Cohort colors (Fig. 1 & S1) — strictly from NPG swatch
COHORT_COL = {
    "both": NPG["coral"],    # Both 2023 & 2024 (42) — Hero Coral
    "y2023": NPG["navy"],    # 2023 only (45) — NPG Deep Navy
    "y2024": NPG["teal"],    # 2024 only (43) — NPG Emerald Teal
    "unobs": "#AEB8C2",      # Spatial context only (115) — Soft Neutral Gray
}

# ---------------------------------------------------------------------------
# Unified NPG Continuous & Diverging Colormaps
# ---------------------------------------------------------------------------
# Unified Diverging Gain Map: Negative (NPG Deep Navy) -> Neutral -> Positive (NPG Coral Red)
# Used consistently in Fig. 1c, Fig. 2c, Fig. 5d, Fig. S1c, Fig. S12d, Fig. S15!
DIV_NPG = LinearSegmentedColormap.from_list(
    "npg_div_navy_coral",
    [
        (0.00, "#21355C"),   # Deep NPG Navy (negative / favors comparator)
        (0.22, "#3C5488"),   # NPG Navy
        (0.40, "#9EB4D4"),   # Soft Steel-Cyan
        (0.50, "#F8F8F6"),   # Clean Neutral Off-White (zero)
        (0.60, "#F6B9A6"),   # Soft NPG Salmon
        (0.78, "#E64B35"),   # NPG Coral Red (positive / favors Information rule)
        (1.00, "#A61F12"),   # Deep NPG Crimson-Coral
    ],
)

# Unified Sequential Remaining-Variance Map (Fig. 2a-b):
# Calm low variance (pale ice) -> high unresolved variance hotspots (deep NPG Navy)
SEQ_VAR = LinearSegmentedColormap.from_list(
    "npg_seq_var",
    [
        (0.00, "#EEF6F7"),   # Low resolved variance (calm pale ice)
        (0.24, "#9FD8D2"),   # Soft NPG Mint
        (0.48, "#4DBBD5"),   # NPG Sky Cyan
        (0.74, "#3C5488"),   # NPG Deep Navy
        (1.00, "#172542"),   # High unresolved variance hotspot
    ],
)

# Unified Sequential Matrix Map (Fig. 2d & Fig. 4b — ΔJ and ΔMSE gains favoring Information rule):
# Warm blush -> NPG Salmon -> NPG Coral Red -> Deep Coral
SEQ_MATRIX = LinearSegmentedColormap.from_list(
    "npg_seq_matrix",
    [
        (0.00, "#FAF6F5"),
        (0.24, "#FAD7CC"),
        (0.52, "#F39B7F"),
        (0.78, "#E64B35"),
        (1.00, "#A32215"),
    ],
)

# Unified Full-Range Point-Source Plume Map (Fig. 4a: [-3.25, +8.54]):
# NPG Navy troughs -> Sky Cyan -> Neutral (0) -> Salmon -> Coral Red -> Deep Crimson peaks
SEQ_PLUME = LinearSegmentedColormap.from_list(
    "npg_seq_plume",
    [
        (0.00, "#243760"),
        (0.22, "#4DBBD5"),
        (0.46, "#F8F8F6"),
        (0.64, "#F39B7F"),
        (0.84, "#E64B35"),
        (1.00, "#8E160E"),
    ],
)

# Keep backward-compatible alias name for any external callers
DIV_TEAL_BROWN = DIV_NPG


def apply_nc_rcparams() -> None:
    """Apply Nature Communications publication rcParams globally."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.titlesize": 8.0,
            "axes.titleweight": "regular",
            "axes.labelsize": 7.5,
            "axes.labelcolor": "#1E293B",
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.fontsize": 7.0,
            "legend.frameon": False,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.60,
            "axes.edgecolor": "#334155",
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.45,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.unicode_minus": False,
            "mathtext.default": "regular",
        }
    )


def figure_panel_tag(
    fig: plt.Figure,
    x_fig: float,
    y_fig: float,
    letter: str,
) -> None:
    """Place panel letter in figure coordinates for strict multi-row column alignment."""
    fig.text(
        x_fig,
        y_fig,
        letter,
        fontsize=9.8,
        fontweight="bold",
        color="#0F172A",
        ha="left",
        va="top",
    )


# ---------------------------------------------------------------------------
# Geospatial / Cartography Helpers
# ---------------------------------------------------------------------------
_SEG_CACHE: Dict[str, List[np.ndarray]] = {}


def load_osm_segments(layer: str = "water") -> List[np.ndarray]:
    if layer not in _SEG_CACHE:
        with np.load(PLOT_DATA_DIR / "SourceData/osm_display_geometries.npz") as z:
            xy, offs = z[f"{layer}_xy"], z[f"{layer}_offsets"]
        _SEG_CACHE[layer] = [xy[a:b] for a, b in zip(offs[:-1], offs[1:])]
    return _SEG_CACHE[layer]


def draw_chengdu_water(
    ax: plt.Axes,
    color: str = "#8AA5B8",
    lw: float = 0.25,
    alpha: float = 0.68,
    zorder: int = 2,
) -> None:
    ax.add_collection(
        LineCollection(
            load_osm_segments("water"),
            colors=color,
            linewidths=lw,
            alpha=alpha,
            rasterized=True,
            zorder=zorder,
        )
    )


def draw_chengdu_hillshade(ax: plt.Axes, alpha: float = 0.34, zorder: int = 0) -> None:
    """Draw subtle topographic shaded relief from archived 3-arcsec SRTM DEM."""
    with np.load(ALG_DATA_DIR / "StrengthenedValidation/terrain_3arcsec.npz") as z:
        elev = z["elevation_m"].astype(float)
        west = float(z["west"])
        north = float(z["north"])
        res = float(z["resolution_degrees"])
    nrows, ncols = elev.shape
    east = west + (ncols - 1) * res
    south = north - (nrows - 1) * res
    elev_ds = elev[::2, ::2]
    ls = LightSource(azdeg=315, altdeg=40)
    hs = ls.hillshade(elev_ds, vert_exag=0.04, dx=180.0, dy=180.0)
    rgb = np.empty((*hs.shape, 3), dtype=float)
    rgb[..., 0] = 0.89 + 0.10 * hs
    rgb[..., 1] = 0.89 + 0.10 * hs
    rgb[..., 2] = 0.88 + 0.11 * hs
    ax.imshow(
        np.clip(rgb, 0, 1),
        extent=[west, east, south, north],
        origin="upper",
        aspect="auto",
        alpha=alpha,
        interpolation="bilinear",
        zorder=zorder,
        rasterized=True,
    )


def style_chengdu_map(
    ax: plt.Axes,
    xlim: Tuple[float, float] = (103.0, 105.02),
    ylim: Tuple[float, float] = (30.0, 31.0),
    show_xlabel: bool = True,
    show_ylabel: bool = True,
    xticks: Iterable[float] = (103, 104, 105),
    yticks: Iterable[float] = (30.0, 30.5, 31.0),
) -> None:
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect(1.0 / math.cos(math.radians(0.5 * (ylim[0] + ylim[1]))))
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_linewidth(0.55)
        ax.spines[sp].set_color("#5A6772")
    ax.set_xticks(list(xticks))
    ax.set_yticks(list(yticks))
    if show_xlabel:
        ax.set_xticklabels([f"{x:g}°E" for x in xticks], fontsize=6.6)
    else:
        ax.set_xticklabels([])
    if show_ylabel:
        ax.set_yticklabels([f"{y:.1f}°N" if y % 1 else f"{int(y)}°N" for y in yticks], fontsize=6.6)
    else:
        ax.set_yticklabels([])
    ax.tick_params(length=2.2, width=0.5, pad=2)


def add_scalebar(
    ax: plt.Axes,
    length_km: float,
    lat_ref: float = 30.5,
    x_frac: float = 0.05,
    y_frac: float = 0.07,
    color: str = "#1E293B",
    fontsize: float = 6.2,
    box_alpha: float = 0.80,
) -> None:
    """Draw a clean metric scalebar in axes-fraction position."""
    km_per_deg_lon = 111.195 * math.cos(math.radians(lat_ref))
    dlon = length_km / km_per_deg_lon
    x0_lim, x1_lim = ax.get_xlim()
    y0_lim, y1_lim = ax.get_ylim()
    x0 = x0_lim + x_frac * (x1_lim - x0_lim)
    y0 = y0_lim + y_frac * (y1_lim - y0_lim)
    h = 0.015 * (y1_lim - y0_lim)
    pad_x = 0.02 * (x1_lim - x0_lim)
    pad_y = 0.03 * (y1_lim - y0_lim)
    if box_alpha > 0:
        ax.add_patch(
            FancyBboxPatch(
                (x0 - pad_x * 0.5, y0 - pad_y * 0.6),
                dlon + pad_x,
                h + pad_y * 2.5,
                boxstyle="round,pad=0.0,rounding_size=0.005",
                facecolor="white",
                edgecolor="none",
                alpha=box_alpha,
                zorder=9,
            )
        )
    ax.plot([x0, x0 + dlon], [y0, y0], color=color, lw=1.4, solid_capstyle="butt", zorder=10)
    ax.plot([x0, x0], [y0 - h, y0 + h], color=color, lw=0.8, zorder=10)
    ax.plot([x0 + dlon, x0 + dlon], [y0 - h, y0 + h], color=color, lw=0.8, zorder=10)
    label = f"{int(length_km)} km" if length_km >= 1 and float(length_km).is_integer() else f"{length_km:g} km"
    ax.text(
        x0 + dlon * 0.5,
        y0 + 1.5 * h,
        label,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        color=color,
        zorder=10,
    )


def annotated_matrix(
    ax: plt.Axes,
    mat: np.ndarray,
    xlabels: List[str],
    ylabels: List[str],
    cmap=SEQ_MATRIX,
    vmin: float = 0.0,
    vmax: float = 30.0,
    fmt: str = ".1f",
    fontsize: float = 6.6,
    grid_color: str = "white",
    grid_lw: float = 0.85,
    markers: Optional[np.ndarray] = None,
) -> matplotlib.image.AxesImage:
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(xlabels)))
    ax.set_xticklabels(xlabels)
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels)
    ax.set_xticks(np.arange(-0.5, mat.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, mat.shape[0], 1), minor=True)
    ax.grid(which="minor", color=grid_color, linestyle="-", linewidth=grid_lw)
    ax.tick_params(which="minor", length=0)
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_linewidth(0.5)
        ax.spines[sp].set_color("#CBD5E1")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if not np.isfinite(v):
                ax.text(j, i, "NA", ha="center", va="center", fontsize=fontsize, color="#64748B")
                continue
            norm_v = (v - vmin) / max(vmax - vmin, 1e-9)
            rgba = im.cmap(np.clip(norm_v, 0, 1))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            txt_col = "white" if lum < 0.54 else "#0F172A"
            txt = format(v, fmt)
            if markers is not None and markers[i, j]:
                txt = txt + "*"
            ax.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=fontsize,
                color=txt_col,
                fontweight="semibold" if lum < 0.48 else "regular",
            )
    return im


# ---------------------------------------------------------------------------
# Automated QA & Export Engine
# ---------------------------------------------------------------------------
def export_figure(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    meta: Optional[dict] = None,
) -> dict:
    """Run automated QA checks and export PDF, SVG, 600-dpi TIFF, and 300-dpi PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    undrawn = set()
    for ax in fig.axes:
        for axis, lim in [(ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())]:
            lo, hi = sorted(lim)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if tick.get_loc() < lo - 1e-9 or tick.get_loc() > hi + 1e-9:
                    undrawn.update([tick.label1, tick.label2])

    cjk_hits = []
    outside_hits = []
    min_font = 999.0
    drawn_boxes = []

    for t in fig.findobj(match=Text):
        txt = t.get_text()
        if t in undrawn or not t.get_visible() or not txt or not txt.strip():
            continue
        fs = float(t.get_fontsize())
        min_font = min(min_font, fs)
        if re.search(r"[\u4e00-\u9fff]", txt):
            cjk_hits.append(txt)
        bb = t.get_window_extent(renderer)
        if bb.width <= 0 or bb.height <= 0:
            continue
        if (
            bb.x0 < -2
            or bb.y0 < -2
            or bb.x1 > fig.bbox.width + 2
            or bb.y1 > fig.bbox.height + 2
        ):
            outside_hits.append(txt)
        drawn_boxes.append((txt.replace("\n", " "), bb))

    overlaps = []
    for i in range(len(drawn_boxes)):
        t1, b1 = drawn_boxes[i]
        for j in range(i + 1, len(drawn_boxes)):
            t2, b2 = drawn_boxes[j]
            ix0 = max(b1.x0 + 1.5, b2.x0 + 1.5)
            iy0 = max(b1.y0 + 1.5, b2.y0 + 1.5)
            ix1 = min(b1.x1 - 1.5, b2.x1 - 1.5)
            iy1 = min(b1.y1 - 1.5, b2.y1 - 1.5)
            if ix1 > ix0 and iy1 > iy0:
                overlaps.append((t1[:30], t2[:30]))

    assert not cjk_hits, f"[{stem}] CJK characters detected: {cjk_hits}"
    assert not outside_hits, f"[{stem}] Out-of-canvas text detected: {outside_hits}"

    for ext in ("pdf", "svg", "png", "tiff"):
        kw = {}
        if ext == "png":
            kw["dpi"] = 300
        elif ext == "tiff":
            kw["dpi"] = 600
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        elif ext in ("pdf", "svg"):
            kw["dpi"] = 600
        fig.savefig(out_dir / f"{stem}.{ext}", **kw)
    plt.close(fig)

    w_in, h_in = fig.get_size_inches()
    qa = {
        "stem": stem,
        "width_mm": round(float(w_in / MM_TO_IN), 1),
        "height_mm": round(float(h_in / MM_TO_IN), 1),
        "min_font_pt": round(min_font, 2),
        "cjk_count": len(cjk_hits),
        "outside_canvas_count": len(outside_hits),
        "text_overlap_pairs": overlaps[:10],
        "meta": meta or {},
    }
    print(
        f"[OK] {stem}: {qa['width_mm']}x{qa['height_mm']} mm | "
        f"min_font={qa['min_font_pt']} pt | overlaps={len(overlaps)}",
        flush=True,
    )
    if overlaps:
        print(f"     WARN overlaps in {stem}: {overlaps[:6]}", flush=True)
    return qa
