"""Phase 2: JRC GHSL (GHS-BUILT-S R2023A, 100 m, 1975-2020) Urbanization Trajectory & Gradient Analysis.

Reads the 15 downloaded 100 m Mollweide GeoTIFF tiles directly via Pillow + pyproj
(no rasterio dependency needed) and performs:
- Analysis 2a: Cross-city built-up surface trajectory (1975, 1990, 2000, 2010, 2020),
  2000-2020 growth rates, and station density per km^2 of built-up surface.
- Analysis 2b: Within-city urbanization-gradient tests:
  (1) Chengdu 245 historical sites: chemical residual |R| & priority-list turnover vs Built_2000 & dBuilt(2000->2020)
  (2) Chengdu 1,000 regional evaluation targets (Bank 0, N=16k, k=200): variance blind-spot gain
      (coverage_route - information_coverage_route) vs urbanization zone & built-up expansion
  (3) Hong Kong 81 stations: 2025 top-17 ranking turnover & residual volatility vs Built_2020 & dBuilt(2000->2020)
  (4) Baltimore Dead Run 99 stations: confirm stationary mature urbanized baseline (1975-2020)
"""
from __future__ import annotations

import json
import math
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
from PIL import Image
from scipy import stats
from shapely.geometry import MultiPoint, Point
from shapely.prepared import prep

Image.MAX_IMAGE_PIXELS = None

GHSL_DIR = Path(__file__).resolve().parents[1] / "GHSL_Tiles"
BASE_NC = Path(__file__).resolve().parents[1]
BASE_EST = BASE_NC / "Code_Data" / "Data"
HK_ROOT = BASE_NC / "Hong_Kong_Validation"
OUT_DIR = BASE_NC / "RecomputedDiagnostics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EPOCHS = [1975, 1990, 2000, 2010, 2020]
TILES = {"Chengdu": "R6_C28", "HongKong": "R7_C29", "Baltimore": "R5_C12"}
TR = pyproj.Transformer.from_crs(
    "EPSG:4326",
    "+proj=moll +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs",
    always_xy=True,
)


def load_ghsl_window(city: str, epoch: int, lon_min: float, lon_max: float, lat_min: float, lat_max: float, pad_m: float = 5000.0):
    """Crop only the city bounding window from the 10000x10000 GeoTIFF for speed & low RAM."""
    tile = TILES[city]
    tif_path = GHSL_DIR / f"GHS_BUILT_S_E{epoch}_GLOBE_R2023A_54009_100_V1_0_{tile}.tif"
    corners_lon = [lon_min, lon_min, lon_max, lon_max]
    corners_lat = [lat_min, lat_max, lat_min, lat_max]
    xs, ys = TR.transform(corners_lon, corners_lat)
    xmin, xmax = min(xs) - pad_m, max(xs) + pad_m
    ymin, ymax = min(ys) - pad_m, max(ys) + pad_m

    with Image.open(tif_path) as im:
        scale = im.tag_v2[33550]  # (dx, dy, 0)
        tie = im.tag_v2[33922]    # (0, 0, 0, x0, y0, 0)
        dx, dy = float(scale[0]), float(scale[1])
        x0, y0 = float(tie[3]), float(tie[4])
        w, h = im.size

        c0 = max(0, int(math.floor((xmin - x0) / dx)))
        c1 = min(w, int(math.ceil((xmax - x0) / dx)))
        r0 = max(0, int(math.floor((y0 - ymax) / dy)))
        r1 = min(h, int(math.ceil((y0 - ymin) / dy)))

        crop = im.crop((c0, r0, c1, r1))
        arr = np.asarray(crop, dtype=np.float32)

    # GHS-BUILT-S values: m^2 of built-up surface per 100m x 100m (10,000 m^2) cell; nodata = 65535
    nodata = arr >= 65535
    frac = np.where(nodata, np.nan, np.clip(arr, 0.0, 10000.0) / 10000.0)
    win_x0 = x0 + c0 * dx
    win_y0 = y0 - r0 * dy
    return frac, win_x0, win_y0, dx, dy


def extract_buffer_means(frac: np.ndarray, x0: float, y0: float, dx: float, dy: float,
                         lats: np.ndarray, lons: np.ndarray, radius_m: float = 1000.0) -> np.ndarray:
    """Mean built-up fraction within a circular buffer of radius_m around each (lat, lon)."""
    xs, ys = TR.transform(lons, lats)
    h, w = frac.shape
    r_pix = int(round(radius_m / dx))
    yy, xx = np.ogrid[-r_pix:r_pix + 1, -r_pix:r_pix + 1]
    disk = (xx * dx) ** 2 + (yy * dy) ** 2 <= radius_m ** 2

    out = np.full(len(lats), np.nan, dtype=float)
    for i, (x, y) in enumerate(zip(xs, ys)):
        c = int(round((x - x0) / dx - 0.5))
        r = int(round((y0 - y) / dy - 0.5))
        r_lo, r_hi = max(0, r - r_pix), min(h, r + r_pix + 1)
        c_lo, c_hi = max(0, c - r_pix), min(w, c + r_pix + 1)
        patch = frac[r_lo:r_hi, c_lo:c_hi]
        mask = disk[r_lo - (r - r_pix):r_hi - (r - r_pix), c_lo - (c - r_pix):c_hi - (c - r_pix)]
        vals = patch[mask]
        vals = vals[np.isfinite(vals)]
        if len(vals):
            out[i] = float(np.mean(vals))
    return out


def polygon_built_stats(frac: np.ndarray, x0: float, y0: float, dx: float, dy: float,
                        lats: np.ndarray, lons: np.ndarray, buffer_m: float = 1000.0) -> dict:
    """Compute area, built-up area (km^2), and built-up fraction inside convex hull (+ buffer_m) of stations."""
    xs, ys = TR.transform(lons, lats)
    hull = MultiPoint(list(zip(xs, ys))).convex_hull.buffer(buffer_m)
    phull = prep(hull)
    h, w = frac.shape
    minx, miny, maxx, maxy = hull.bounds
    c0 = max(0, int(math.floor((minx - x0) / dx)))
    c1 = min(w, int(math.ceil((maxx - x0) / dx)))
    r0 = max(0, int(math.floor((y0 - maxy) / dy)))
    r1 = min(h, int(math.ceil((y0 - miny) / dy)))

    # Cell centers — vectorized Shapely 2.x contains_xy (milliseconds even for 2M pixels)
    import shapely
    cx = x0 + (np.arange(c0, c1) + 0.5) * dx
    cy = y0 - (np.arange(r0, r1) + 0.5) * dy
    xx, yy = np.meshgrid(cx, cy)
    sub = frac[r0:r1, c0:c1]
    in_mask = shapely.contains_xy(hull, xx, yy)
    vals = sub[in_mask]
    vals = vals[np.isfinite(vals)]
    cell_area_km2 = (dx * dy) / 1e6
    domain_area_km2 = len(vals) * cell_area_km2
    built_area_km2 = float(np.sum(vals)) * cell_area_km2
    built_frac = float(np.mean(vals)) if len(vals) else np.nan
    return {
        "domain_area_km2": domain_area_km2,
        "built_area_km2": built_area_km2,
        "built_frac": built_frac,
        "n_cells": int(len(vals)),
    }


def read_fig1_sections():
    p = BASE_NC / "FigureInputs" / "Main_Figures" / "Figure_5_Source_Data.txt"
    lines = p.read_text(encoding="utf-8").splitlines()
    idx = [i for i, ln in enumerate(lines) if ln.startswith("[Panel")]
    idx.append(len(lines))
    dfs = []
    for a, b in zip(idx[:-1], idx[1:]):
        block = "\n".join(ln for ln in lines[a + 1:b] if ln.strip())
        dfs.append(pd.read_csv(StringIO(block)))
    return dfs  # [sites_245, panel_c_DR, rank_2023, rank_2024]


def read_fig2_targets():
    p = BASE_NC / "FigureInputs" / "Main_Figures" / "Figure_1_Source_Data.txt"
    lines = p.read_text(encoding="utf-8").splitlines()
    end = next(i for i in range(1, len(lines)) if lines[i].startswith("[Panel"))
    block = "\n".join(ln for ln in lines[1:end] if ln.strip())
    return pd.read_csv(StringIO(block))


def main():
    print("Running Phase 2: GHSL 1975-2020 Urbanization Trajectory & Gradient Analysis...\n")

    # Load city coordinates
    f1_sites, f1_dr, f1_r23, f1_r24 = read_fig1_sections()
    f2_targs = read_fig2_targets()
    hk_sm = pd.read_csv(HK_ROOT / "02_data" / "station_months.csv")
    hk_meta = hk_sm[hk_sm.common_station].drop_duplicates("station")[["station", "river", "zone", "latitude", "longitude"]].sort_values("station").reset_index(drop=True)
    dr_sites = pd.read_csv(BASE_EST / "ExternalValidation" / "historical_site_features.csv")
    # Fix known DRSN90 longitude sign typo documented in external_validation.py (only for geographic plotting/GHSL lookup)
    dr_sites["lon_clean"] = np.where(dr_sites["Longitude"] > 0, -dr_sites["Longitude"], dr_sites["Longitude"])

    # =====================================================================
    # ANALYSIS 2a: CROSS-CITY BUILT-UP TRAJECTORIES (1975-2020)
    # =====================================================================
    # Domains:
    # - Chengdu Regional (16k extent: 30.04-30.928 N, 103.0037-104.993 E)
    # - Chengdu Historical 245-site hull (+1 km buffer)
    # - Hong Kong 81-station hull (+1 km buffer)
    # - Baltimore Dead Run 99-station hull (+0.5 km buffer -> ~10 km^2 urban stream catchment)
    cd_reg_bbox = (103.0037, 104.9930, 30.040, 30.928)
    cd_245_bbox = (f1_sites.longitude.min(), f1_sites.longitude.max(), f1_sites.latitude.min(), f1_sites.latitude.max())
    hk_bbox = (hk_meta.longitude.min(), hk_meta.longitude.max(), hk_meta.latitude.min(), hk_meta.latitude.max())
    dr_bbox = (dr_sites.lon_clean.min(), dr_sites.lon_clean.max(), dr_sites.Latitude.min(), dr_sites.Latitude.max())

    traj_rows = []
    # Keep extracted site-level built-up arrays for Analysis 2b
    cd_245_built = {}
    cd_targ_built = {}
    hk_81_built = {}
    dr_99_built = {}

    for epoch in EPOCHS:
        # 1. Chengdu Regional + 245 sites + 1,000 targets
        frac_cd, x0_cd, y0_cd, dx_cd, dy_cd = load_ghsl_window("Chengdu", epoch, *cd_reg_bbox, pad_m=3000.0)
        # Regional extent mean (inside exact config bbox)
        xs_c, ys_c = TR.transform([cd_reg_bbox[0], cd_reg_bbox[0], cd_reg_bbox[1], cd_reg_bbox[1]],
                                  [cd_reg_bbox[2], cd_reg_bbox[3], cd_reg_bbox[2], cd_reg_bbox[3]])
        st_cd_reg = polygon_built_stats(
            frac_cd, x0_cd, y0_cd, dx_cd, dy_cd,
            np.array([cd_reg_bbox[2], cd_reg_bbox[3], cd_reg_bbox[2], cd_reg_bbox[3]]),
            np.array([cd_reg_bbox[0], cd_reg_bbox[0], cd_reg_bbox[1], cd_reg_bbox[1]]),
            buffer_m=0.0,
        )
        st_cd_245 = polygon_built_stats(frac_cd, x0_cd, y0_cd, dx_cd, dy_cd,
                                        f1_sites.latitude.to_numpy(), f1_sites.longitude.to_numpy(), buffer_m=1000.0)
        cd_245_built[epoch] = extract_buffer_means(frac_cd, x0_cd, y0_cd, dx_cd, dy_cd,
                                                   f1_sites.latitude.to_numpy(), f1_sites.longitude.to_numpy(), radius_m=1000.0)
        cd_targ_built[epoch] = extract_buffer_means(frac_cd, x0_cd, y0_cd, dx_cd, dy_cd,
                                                    f2_targs.latitude.to_numpy(), f2_targs.longitude.to_numpy(), radius_m=1000.0)

        # 2. Hong Kong 81 stations
        frac_hk, x0_hk, y0_hk, dx_hk, dy_hk = load_ghsl_window("HongKong", epoch, *hk_bbox, pad_m=3000.0)
        st_hk = polygon_built_stats(frac_hk, x0_hk, y0_hk, dx_hk, dy_hk,
                                    hk_meta.latitude.to_numpy(), hk_meta.longitude.to_numpy(), buffer_m=1000.0)
        hk_81_built[epoch] = extract_buffer_means(frac_hk, x0_hk, y0_hk, dx_hk, dy_hk,
                                                  hk_meta.latitude.to_numpy(), hk_meta.longitude.to_numpy(), radius_m=1000.0)

        # 3. Baltimore Dead Run 99 stations (note: watershed area ~14.3 km^2; use 500 m buffer around main stem)
        frac_dr, x0_dr, y0_dr, dx_dr, dy_dr = load_ghsl_window("Baltimore", epoch, *dr_bbox, pad_m=3000.0)
        st_dr = polygon_built_stats(frac_dr, x0_dr, y0_dr, dx_dr, dy_dr,
                                    dr_sites.Latitude.to_numpy(), dr_sites.lon_clean.to_numpy(), buffer_m=500.0)
        dr_99_built[epoch] = extract_buffer_means(frac_dr, x0_dr, y0_dr, dx_dr, dy_dr,
                                                  dr_sites.Latitude.to_numpy(), dr_sites.lon_clean.to_numpy(), radius_m=500.0)

        for label, st, n_stations in [
            ("Chengdu_Regional", st_cd_reg, 245),
            ("Chengdu_245Hull", st_cd_245, 245),
            ("HongKong_81Hull", st_hk, 81),
            ("Baltimore_DeadRun", st_dr, 99),
        ]:
            traj_rows.append({
                "domain": label, "epoch": epoch,
                "domain_area_km2": st["domain_area_km2"],
                "built_area_km2": st["built_area_km2"],
                "built_frac_pct": st["built_frac"] * 100.0,
                "n_stations": n_stations,
                "stations_per_km2_built": n_stations / st["built_area_km2"] if st["built_area_km2"] > 0 else np.nan,
            })

    traj_df = pd.DataFrame(traj_rows)
    print("=" * 80)
    print("ANALYSIS 2a: CROSS-CITY BUILT-UP SURFACE TRAJECTORIES (GHSL 100 m, 1975-2020)")
    print("=" * 80)
    print(traj_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n--- 2000->2020 & 1975->2020 Growth Summary ---")
    growth_summary = {}
    for dom, grp in traj_df.groupby("domain"):
        g = grp.set_index("epoch")
        b75, b00, b20 = g.loc[1975, "built_frac_pct"], g.loc[2000, "built_frac_pct"], g.loc[2020, "built_frac_pct"]
        rel_00_20 = (b20 - b00) / b00 * 100.0
        rel_75_20 = (b20 - b75) / b75 * 100.0
        dens_20 = g.loc[2020, "stations_per_km2_built"]
        growth_summary[dom] = {
            "built_1975_pct": float(b75), "built_2000_pct": float(b00), "built_2020_pct": float(b20),
            "abs_gain_2000_2020_pp": float(b20 - b00), "rel_growth_2000_2020_pct": float(rel_00_20),
            "rel_growth_1975_2020_pct": float(rel_75_20), "stations_per_km2_built_2020": float(dens_20),
        }
        print(f"  {dom:18s}: 1975={b75:5.2f}% -> 2000={b00:5.2f}% -> 2020={b20:5.2f}% | "
              f"2000-2020: +{b20-b00:5.2f} pp (+{rel_00_20:6.1f}%) | 2020 density={dens_20:.3f} sta/km^2 built")

    # =====================================================================
    # ANALYSIS 2b-1: CHENGDU 245 SITES — CHEMICAL RESIDUAL |R| & TURNOVER
    # =====================================================================
    cd_df = f1_sites.merge(f1_dr, on="spatial_point_id", how="left")
    for ep in EPOCHS:
        cd_df[f"built_{ep}"] = cd_245_built[ep]
    cd_df["d_built_00_20"] = cd_df["built_2020"] - cd_df["built_2000"]
    cd_df["d_built_75_20"] = cd_df["built_2020"] - cd_df["built_1975"]
    cd_df["abs_R"] = cd_df["chemical_signal_residual"].abs()

    # Classify urbanization regime cleanly
    def classify_cd(row):
        if row["built_2000"] >= 0.25:
            return "Established_core"
        elif row["d_built_00_20"] >= 0.10:
            return "Recent_expansion"
        else:
            return "Low_built_fringe"

    cd_df["urban_class"] = cd_df.apply(classify_cd, axis=1)

    # Mark priority-list turnover in 2023 (top-18) and 2024 (top-17)
    f1_r23["turn_2023"] = (f1_r23["priority_rank_visible_common"] <= 18) != (f1_r23["priority_rank_integrated_common"] <= 18)
    f1_r24["turn_2024"] = (f1_r24["priority_rank_visible_common"] <= 17) != (f1_r24["priority_rank_integrated_common"] <= 17)
    cd_df = cd_df.merge(f1_r23[["spatial_point_id", "turn_2023", "chemical_signal_residual"]].rename(columns={"chemical_signal_residual": "R_2023"}), on="spatial_point_id", how="left")
    cd_df = cd_df.merge(f1_r24[["spatial_point_id", "turn_2024"]], on="spatial_point_id", how="left")

    print("\n" + "=" * 80)
    print("ANALYSIS 2b-1: CHENGDU 245 SITES — URBANIZATION GRADIENT vs |R| & TURNOVER")
    print("=" * 80)
    obs24 = cd_df[cd_df["chemical_observed"] == True].copy()
    print("Class counts (all 245 sites):", cd_df["urban_class"].value_counts().to_dict())
    print("Class counts (85 obs in 2024):", obs24["urban_class"].value_counts().to_dict())
    print("\nBy urban_class (2024 observed n=85):")
    print(obs24.groupby("urban_class").agg(
        n=("spatial_point_id", "size"),
        med_built_2000=("built_2000", "median"),
        med_built_2020=("built_2020", "median"),
        med_d_built=("d_built_00_20", "median"),
        med_abs_R=("abs_R", "median"),
        mean_abs_R=("abs_R", "mean"),
        mean_R=("chemical_signal_residual", "mean"),
        n_turn_2024=("turn_2024", lambda s: int(s.fillna(False).sum())),
    ).to_string())

    # Spearman & Kruskal-Wallis tests on 2024 n=85
    rho_absR_db, p_absR_db = stats.spearmanr(obs24["d_built_00_20"], obs24["abs_R"])
    rho_absR_b20, p_absR_b20 = stats.spearmanr(obs24["built_2020"], obs24["abs_R"])
    rho_R_db, p_R_db = stats.spearmanr(obs24["d_built_00_20"], obs24["chemical_signal_residual"])
    rho_R_b20, p_R_b20 = stats.spearmanr(obs24["built_2020"], obs24["chemical_signal_residual"])
    groups_cd = [g["abs_R"].to_numpy() for _, g in obs24.groupby("urban_class")]
    kw_H, kw_p = stats.kruskal(*groups_cd)
    print(f"\n  Spearman(|R_2024|, dBuilt 2000-2020): rho={rho_absR_db:+.3f}, p={p_absR_db:.4f}")
    print(f"  Spearman(|R_2024|, Built_2020):       rho={rho_absR_b20:+.3f}, p={p_absR_b20:.4f}")
    print(f"  Spearman(R_2024, dBuilt 2000-2020):   rho={rho_R_db:+.3f}, p={p_R_db:.4f}")
    print(f"  Spearman(R_2024, Built_2020):         rho={rho_R_b20:+.3f}, p={p_R_b20:.4f}")
    print(f"  Kruskal-Wallis(|R_2024| across 3 classes): H={kw_H:.3f}, p={kw_p:.4f}")

    # Inspect the exact turnover sites in 2023 (6 changed: 3 in, 3 out) & 2024 (4 changed: 2 in, 2 out)
    print("\n  Exact 2023 turnover sites (n=6):")
    print(cd_df[cd_df["turn_2023"] == True][["spatial_point_id", "urban_class", "built_2000", "built_2020", "d_built_00_20", "R_2023"]].to_string(index=False))
    print("\n  Exact 2024 turnover sites (n=4):")
    print(cd_df[cd_df["turn_2024"] == True][["spatial_point_id", "urban_class", "built_2000", "built_2020", "d_built_00_20", "chemical_signal_residual"]].to_string(index=False))

    # =====================================================================
    # ANALYSIS 2b-2: CHENGDU 1,000 REGIONAL TARGETS — VARIANCE BLIND SPOTS
    # =====================================================================
    t_df = f2_targs.copy()
    for ep in EPOCHS:
        t_df[f"built_{ep}"] = cd_targ_built[ep]
    t_df["d_built_00_20"] = t_df["built_2020"] - t_df["built_2000"]
    # Classify 1,000 regional targets
    t_df["urban_class"] = t_df.apply(classify_cd, axis=1)
    # Distance from Chengdu urban center (depot: 30.6247, 104.0114)
    dlat = (t_df["latitude"] - 30.6247) * 111.195
    dlon = (t_df["longitude"] - 104.0114) * 111.195 * math.cos(math.radians(30.6247))
    t_df["dist_core_km"] = np.sqrt(dlat ** 2 + dlon ** 2)

    print("\n" + "=" * 80)
    print("ANALYSIS 2b-2: CHENGDU 1,000 REGIONAL TARGETS — VARIANCE BLIND SPOT vs URBANIZATION")
    print("=" * 80)
    print(t_df.groupby("urban_class").agg(
        n=("evaluation_row", "size"),
        med_dist_core_km=("dist_core_km", "median"),
        med_built_2020=("built_2020", "median"),
        med_d_built=("d_built_00_20", "median"),
        mean_cov_var=("coverage_route", "mean"),
        mean_prim_var=("information_coverage_route", "mean"),
        mean_gain=("baseline_minus_information", "mean"),
        med_gain=("baseline_minus_information", "median"),
        frac_prim_better=("baseline_minus_information", lambda s: float(np.mean(s > 0))),
    ).to_string())

    rho_g_b20, p_g_b20 = stats.spearmanr(t_df["built_2020"], t_df["baseline_minus_information"])
    rho_g_db, p_g_db = stats.spearmanr(t_df["d_built_00_20"], t_df["baseline_minus_information"])
    rho_g_dist, p_g_dist = stats.spearmanr(t_df["dist_core_km"], t_df["baseline_minus_information"])
    kw_t_H, kw_t_p = stats.kruskal(*[g["baseline_minus_information"].to_numpy() for _, g in t_df.groupby("urban_class")])
    print(f"\n  Spearman(variance_gain, Built_2020):       rho={rho_g_b20:+.3f}, p={p_g_b20:.3e}")
    print(f"  Spearman(variance_gain, dBuilt 2000-2020): rho={rho_g_db:+.3f}, p={p_g_db:.3e}")
    print(f"  Spearman(variance_gain, dist_core_km):     rho={rho_g_dist:+.3f}, p={p_g_dist:.3e}")
    print(f"  Kruskal-Wallis(variance_gain across 3 classes): H={kw_t_H:.2f}, p={kw_t_p:.3e}")

    # =====================================================================
    # ANALYSIS 2b-3: HONG KONG 81 STATIONS — MISCLASSIFICATION & VOLATILITY
    # =====================================================================
    hk_df = hk_meta.copy()
    for ep in EPOCHS:
        hk_df[f"built_{ep}"] = hk_81_built[ep]
    hk_df["d_built_00_20"] = hk_df["built_2020"] - hk_df["built_2000"]
    hk_df["d_built_75_20"] = hk_df["built_2020"] - hk_df["built_1975"]

    # Compute each station's 2025 monthly priority misclassification count (history vs truth top-17)
    # and 2025 residual MAE / SD from heldout_predictions.csv (history policy)
    hp = pd.read_csv(HK_ROOT / "06_results" / "prediction" / "heldout_predictions.csv")
    hp_hist = hp[hp.policy == "history"].copy()
    # In each month 1..12, identify true top-17 and history-prior top-17
    misclass = {s: 0 for s in hk_df["station"]}
    for m, grp in hp_hist.groupby("month"):
        true_top = set(grp.nlargest(17, "observed_log1p")["station"])
        hist_top = set(grp.nlargest(17, "prior_log1p")["station"])
        diff = true_top ^ hist_top
        for s in diff:
            misclass[s] += 1
    st_err = hp_hist.groupby("station", as_index=False).agg(
        mae_2025=("mean_abs_error", "mean"),
        rmse_2025=("mean_sq_error", lambda s: math.sqrt(float(np.mean(s)))),
    )
    hk_df["misclass_months_2025"] = hk_df["station"].map(misclass)
    hk_df = hk_df.merge(st_err, on="station", how="left")
    hk_df["hk_built_tertile"] = pd.qcut(hk_df["built_2020"], 3, labels=["Low_built", "Mid_built", "High_built"])

    print("\n" + "=" * 80)
    print("ANALYSIS 2b-3: HONG KONG 81 STATIONS — BUILT-UP GRADIENT vs PRIORITY TURNOVER")
    print("=" * 80)
    print(hk_df.groupby("hk_built_tertile", observed=False).agg(
        n=("station", "size"),
        med_built_2020=("built_2020", "median"),
        med_d_built_00_20=("d_built_00_20", "median"),
        mean_misclass_months=("misclass_months_2025", "mean"),
        any_misclass_frac=("misclass_months_2025", lambda s: float(np.mean(s > 0))),
        mean_mae_2025=("mae_2025", "mean"),
    ).to_string())

    rho_hk_m_b20, p_hk_m_b20 = stats.spearmanr(hk_df["built_2020"], hk_df["misclass_months_2025"])
    rho_hk_m_db, p_hk_m_db = stats.spearmanr(hk_df["d_built_00_20"], hk_df["misclass_months_2025"])
    rho_hk_e_b20, p_hk_e_b20 = stats.spearmanr(hk_df["built_2020"], hk_df["mae_2025"])
    rho_hk_e_db, p_hk_e_db = stats.spearmanr(hk_df["d_built_00_20"], hk_df["mae_2025"])
    print(f"\n  Spearman(misclass_months, Built_2020):       rho={rho_hk_m_b20:+.3f}, p={p_hk_m_b20:.4f}")
    print(f"  Spearman(misclass_months, dBuilt 2000-2020): rho={rho_hk_m_db:+.3f}, p={p_hk_m_db:.4f}")
    print(f"  Spearman(MAE_2025, Built_2020):              rho={rho_hk_e_b20:+.3f}, p={p_hk_e_b20:.4f}")
    print(f"  Spearman(MAE_2025, dBuilt 2000-2020):        rho={rho_hk_e_db:+.3f}, p={p_hk_e_db:.4f}")

    # =====================================================================
    # ANALYSIS 2b-4: BALTIMORE DEAD RUN 99 STATIONS — MATURE BASELINE CHECK
    # =====================================================================
    print("\n" + "=" * 80)
    print("ANALYSIS 2b-4: BALTIMORE DEAD RUN 99 STATIONS (500 m buffer built-up)")
    print("=" * 80)
    for ep in EPOCHS:
        v = dr_99_built[ep] * 100.0
        print(f"  E{ep}: mean={np.mean(v):.2f}%, median={np.median(v):.2f}%, IQR=[{np.percentile(v,25):.2f}%, {np.percentile(v,75):.2f}%]")

    # Save all Phase 2 outputs
    traj_df.to_csv(OUT_DIR / "phase2_ghsl_trajectories.csv", index=False)
    cd_df.to_csv(OUT_DIR / "phase2_chengdu_245_ghsl.csv", index=False)
    t_df.to_csv(OUT_DIR / "phase2_chengdu_1000targets_ghsl.csv", index=False)
    hk_df.to_csv(OUT_DIR / "phase2_hk_81_ghsl.csv", index=False)
    summary = {
        "growth_summary": growth_summary,
        "chengdu_245_tests": {
            "spearman_absR_dBuilt": [float(rho_absR_db), float(p_absR_db)],
            "spearman_absR_Built2020": [float(rho_absR_b20), float(p_absR_b20)],
            "spearman_R_dBuilt": [float(rho_R_db), float(p_R_db)],
            "spearman_R_Built2020": [float(rho_R_b20), float(p_R_b20)],
            "kruskal_absR_3class": [float(kw_H), float(kw_p)],
        },
        "chengdu_1000targets_tests": {
            "spearman_gain_Built2020": [float(rho_g_b20), float(p_g_b20)],
            "spearman_gain_dBuilt": [float(rho_g_db), float(p_g_db)],
            "spearman_gain_distCore": [float(rho_g_dist), float(p_g_dist)],
            "kruskal_gain_3class": [float(kw_t_H), float(kw_t_p)],
        },
        "hk_81_tests": {
            "spearman_misclass_Built2020": [float(rho_hk_m_b20), float(p_hk_m_b20)],
            "spearman_misclass_dBuilt": [float(rho_hk_m_db), float(p_hk_m_db)],
            "spearman_mae_Built2020": [float(rho_hk_e_b20), float(p_hk_e_b20)],
            "spearman_mae_dBuilt": [float(rho_hk_e_db), float(p_hk_e_db)],
        },
    }
    (OUT_DIR / "phase2_ghsl_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 2 outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
