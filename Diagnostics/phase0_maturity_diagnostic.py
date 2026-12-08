"""Phase 0 Feasibility Diagnostic: Network Maturity (d_s / L and k / N) Across Three Cities.

Computes:
1. Empirical spatial correlation length L_HK for Hong Kong (2023-2024 residuals, 81 stations).
2. Characteristic spacing d_s (both geometric sqrt(A/k) or L_reach/k AND actual median NN distance
   among selected sites) divided by correlation length L across:
   - Chengdu regional 30 N x k designs (variance J reduction vs coverage_route)
   - Chengdu 18 equal-cost designs (variance J reduction vs coverage_route)
   - Chengdu 2024 prescreened 6-block replay (4 budgets; measured MSE reduction vs coverage_route)
   - Baltimore Dead Run (n=10, 20, 30; measured 4-ion standardized MSE reduction vs coverage_route & random)
   - Hong Kong 5-fold held-out prediction (n=13; measured MSE & RMSE reduction vs coverage_route & random)
   - Hong Kong priority audits (n=9, 17, 25; recorded for reference spacing, separate endpoint)
3. Mechanistic check of why Chengdu N x k peaks at k/N = 2.5% across all N = 1k..16k.
4. Saves diagnostic summary JSON/CSV and multi-panel figure for inspection.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist, pdist, squareform
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_NC = Path(__file__).resolve().parents[1]
BASE_EST = BASE_NC / "Code_Data" / "Data"
HK_ROOT = BASE_NC / "Hong_Kong_Validation"
OUT_DIR = BASE_NC / "RecomputedDiagnostics"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def haversine_matrix_km(latlon_a: np.ndarray, latlon_b: np.ndarray | None = None) -> np.ndarray:
    a = np.radians(latlon_a)
    b = a if latlon_b is None else np.radians(latlon_b)
    dlat = a[:, None, 0] - b[None, :, 0]
    dlon = a[:, None, 1] - b[None, :, 1]
    h = np.sin(dlat / 2) ** 2 + np.cos(a[:, None, 0]) * np.cos(b[None, :, 0]) * np.sin(dlon / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def local_xy_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat0 = np.mean(lat)
    x = (lon - np.mean(lon)) * 111.19508 * math.cos(math.radians(lat0))
    y = (lat - np.mean(lat)) * 111.19508
    return np.column_stack([x, y])


def median_nn_km(latlon: np.ndarray) -> float:
    if len(latlon) < 2:
        return np.nan
    d = haversine_matrix_km(latlon)
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(axis=1)))


def convex_hull_area_km2(lat: np.ndarray, lon: np.ndarray) -> float:
    xy = local_xy_km(lat, lon)
    hull = ConvexHull(xy)
    return float(hull.volume)  # In 2D scipy ConvexHull, .volume is area!


# =====================================================================
# 1. HONG KONG EMPIRICAL SPATIAL CORRELATION LENGTH L_HK
# =====================================================================
def analyze_hk_correlation():
    sm = pd.read_csv(HK_ROOT / "02_data" / "station_months.csv")
    sm = sm[sm.common_station].copy()
    sm["quarter"] = (sm.month - 1) // 3 + 1
    sm["z"] = np.log1p(sm["nitrate_half_mgN_L"])
    sm = sm[sm.z.notna()].copy()

    train = sm[sm.year.isin([2023, 2024])].copy()
    ids = np.sort(train.station.unique())

    # Exact seasonal median priors from design.py
    annual = train.groupby("station").z.median().reindex(ids)
    quarter = train.groupby(["station", "quarter"]).z.median().unstack().reindex(ids)
    for q in range(1, 5):
        quarter[q] = quarter[q].fillna(annual)
    lookup = quarter[[1, 2, 3, 4]].rename_axis(index="station", columns="quarter").stack()
    train["prior"] = lookup.reindex(pd.MultiIndex.from_frame(train[["station", "quarter"]])).to_numpy()
    train["residual"] = train.z - train.prior

    # Empirical residual matrix (24 months x 81 stations)
    mat = train.pivot(index=["year", "month"], columns="station", values="residual").reindex(columns=ids)
    centered = mat.subtract(mat.mean(axis=0)).fillna(0.0)
    corr_mat = np.corrcoef(centered.to_numpy().T)
    # Also compute unshrunk empirical covariance & semivariogram
    vals = centered.to_numpy()
    cov_emp = vals.T @ vals / (len(vals) - 1)

    meta = train.loc[:, ["station", "river", "zone", "latitude", "longitude"]].drop_duplicates("station").set_index("station").loc[ids].reset_index()
    coords = meta[["latitude", "longitude"]].to_numpy(float)
    d_km = haversine_matrix_km(coords)
    rivers = meta["river"].to_numpy()
    same_river = (rivers[:, None] == rivers[None, :])

    iu, ju = np.triu_indices(len(ids), k=1)
    pair_d = d_km[iu, ju]
    pair_r = corr_mat[iu, ju]
    pair_same_river = same_river[iu, ju]
    # Empirical semivariance across time-averaged station residuals: 0.5 * E[(e_i - e_j)^2]
    # Standardized by mean station variance so sill ~ 1
    sd_i = np.sqrt(np.diag(cov_emp))
    std_vals = vals / np.where(sd_i > 1e-12, sd_i, 1.0)
    pair_semi = np.array([0.5 * np.mean((std_vals[:, i] - std_vals[:, j]) ** 2) for i, j in zip(iu, ju)])

    # Distance bins for empirical correlogram & semivariogram
    edges = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 45.0])
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (pair_d >= lo) & (pair_d < hi)
        if m.sum() >= 5:
            bins.append({
                "d_lo": lo, "d_hi": hi, "d_mid": float(np.median(pair_d[m])),
                "d_mean": float(np.mean(pair_d[m])), "n_pairs": int(m.sum()),
                "mean_corr": float(np.mean(pair_r[m])),
                "se_corr": float(np.std(pair_r[m], ddof=1) / np.sqrt(m.sum())),
                "mean_semi": float(np.mean(pair_semi[m])),
                "same_river_frac": float(np.mean(pair_same_river[m])),
            })
    bdf = pd.DataFrame(bins)

    # Fit exponential and Gaussian correlograms to ALL pairs (and to binned means)
    def exp_corr(d, c0, L, c_inf):
        return c_inf + c0 * np.exp(-d / L)

    def exp_corr_zero(d, c0, L):
        return c0 * np.exp(-d / L)

    def gauss_corr_zero(d, c0, L):
        return c0 * np.exp(-0.5 * (d / L) ** 2)

    p_exp_all, _ = curve_fit(exp_corr_zero, pair_d, pair_r, p0=[0.5, 5.0], bounds=([0.01, 0.1], [1.0, 100.0]))
    p_gau_all, _ = curve_fit(gauss_corr_zero, pair_d, pair_r, p0=[0.5, 5.0], bounds=([0.01, 0.1], [1.0, 100.0]))
    p_exp_bin, _ = curve_fit(exp_corr_zero, bdf["d_mean"].to_numpy(), bdf["mean_corr"].to_numpy(),
                             sigma=bdf["se_corr"].to_numpy(), p0=[0.5, 5.0], bounds=([0.01, 0.1], [1.0, 100.0]))
    p_gau_bin, _ = curve_fit(gauss_corr_zero, bdf["d_mean"].to_numpy(), bdf["mean_corr"].to_numpy(),
                             sigma=bdf["se_corr"].to_numpy(), p0=[0.5, 5.0], bounds=([0.01, 0.1], [1.0, 100.0]))
    p_exp_inf, _ = curve_fit(exp_corr, pair_d, pair_r, p0=[0.4, 3.0, 0.1], bounds=([0.0, 0.1, -0.5], [1.0, 100.0, 0.5]))

    # R^2 on binned means
    y_b = bdf["mean_corr"].to_numpy()
    r2_exp_bin = 1.0 - np.sum((y_b - exp_corr_zero(bdf["d_mean"].to_numpy(), *p_exp_bin)) ** 2) / np.sum((y_b - y_b.mean()) ** 2)
    r2_gau_bin = 1.0 - np.sum((y_b - gauss_corr_zero(bdf["d_mean"].to_numpy(), *p_gau_bin)) ** 2) / np.sum((y_b - y_b.mean()) ** 2)

    # Also check same-river only pairs
    sr_d, sr_r = pair_d[pair_same_river], pair_r[pair_same_river]
    cr_d, cr_r = pair_d[~pair_same_river], pair_r[~pair_same_river]
    p_exp_sr, _ = curve_fit(exp_corr_zero, sr_d, sr_r, p0=[0.6, 3.0], bounds=([0.01, 0.05], [1.0, 50.0]))

    # Same-river nearest neighbor & all-station nearest neighbor
    area_hk_hull = convex_hull_area_km2(coords[:, 0], coords[:, 1])
    nn_all_81 = median_nn_km(coords)

    # Check actual selected designs in HK 5-fold prediction & priority audits
    fd = pd.read_csv(HK_ROOT / "06_results" / "prediction" / "fold_designs.csv")
    st_coord = meta.set_index("station")[["latitude", "longitude"]]
    pred_nn = {}
    for pol in ["information_coverage_route", "coverage_route", "maximin", "random"]:
        sub = fd[fd.policy == pol]
        nns = []
        for s_str in sub["selected"].dropna():
            sids = s_str.split("|")
            nns.append(median_nn_km(st_coord.loc[sids].to_numpy(float)))
        pred_nn[pol] = float(np.mean(nns))

    # HK prediction MSE and RMSE reductions
    m_err = pd.read_csv(HK_ROOT / "06_results" / "prediction" / "monthly_errors.csv")
    pol_mse = m_err.groupby("policy")["mse"].mean()
    pol_rmse = m_err.groupby("policy")["rmse_log"].mean()
    hk_mse_red_vs_cov = (1.0 - pol_mse["information_coverage_route"] / pol_mse["coverage_route"]) * 100.0
    hk_rmse_red_vs_cov = (1.0 - pol_rmse["information_coverage_route"] / pol_rmse["coverage_route"]) * 100.0
    hk_mse_red_vs_rand = (1.0 - pol_mse["information_coverage_route"] / pol_mse["random"]) * 100.0
    hk_rmse_red_vs_rand = (1.0 - pol_rmse["information_coverage_route"] / pol_rmse["random"]) * 100.0

    # HK priority selections (budgets 10%, 20%, 30% -> n=9, 17, 25 steps)
    ps = pd.read_csv(HK_ROOT / "06_results" / "priority" / "primary_selections.csv")
    hk_prio_nn = {}
    for b_pct, n_step in [(10, 9), (20, 17), (30, 25)]:
        sub = ps[(ps.step <= n_step) & (ps.policy == "boundary_route")]
        if len(sub):
            nns = []
            for m, grp in sub.groupby("month"):
                sids = grp["station"].tolist()
                if len(sids) >= 2:
                    nns.append(median_nn_km(st_coord.loc[sids].to_numpy(float)))
            hk_prio_nn[b_pct] = (n_step, float(np.mean(nns)))

    return {
        "bins": bdf,
        "pair_d": pair_d, "pair_r": pair_r, "pair_same_river": pair_same_river,
        "p_exp_all": p_exp_all, "p_gau_all": p_gau_all,
        "p_exp_bin": p_exp_bin, "p_gau_bin": p_gau_bin,
        "p_exp_inf": p_exp_inf, "p_exp_sr": p_exp_sr,
        "r2_exp_bin": float(r2_exp_bin), "r2_gau_bin": float(r2_gau_bin),
        "same_river_mean_r": float(np.mean(sr_r)), "same_river_n": int(len(sr_r)), "same_river_med_d": float(np.median(sr_d)),
        "cross_river_mean_r": float(np.mean(cr_r)), "cross_river_n": int(len(cr_r)), "cross_river_med_d": float(np.median(cr_d)),
        "area_hk_hull_km2": area_hk_hull,
        "nn_all_81_km": nn_all_81,
        "pred_nn_km": pred_nn,
        "hk_mse_red_vs_cov": float(hk_mse_red_vs_cov),
        "hk_rmse_red_vs_cov": float(hk_rmse_red_vs_cov),
        "hk_mse_red_vs_rand": float(hk_mse_red_vs_rand),
        "hk_rmse_red_vs_rand": float(hk_rmse_red_vs_rand),
        "hk_prio_nn": hk_prio_nn,
        "coords": coords,
    }


# =====================================================================
# 2. CHENGDU REGIONAL 30 DESIGNS (N x k) & MECHANISTIC CHECK
# =====================================================================
def analyze_chengdu_regional():
    # Read 30-design matrix from Figure_2_Source_Data.txt
    f2_path = BASE_NC / "FigureInputs" / "Main_Figures" / "Figure_1_Source_Data.txt"
    with open(f2_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    header_idx = next(i for i, ln in enumerate(lines) if ln.startswith("candidate_pool_size,budget,"))
    from io import StringIO
    df30 = pd.read_csv(StringIO("".join(lines[header_idx:])))

    # Read candidate coordinates & frozen sequences for banks 0..2
    b0 = pd.read_csv(BASE_EST / "UQInputs" / "bank0_candidate_features.csv")
    area_bbox = (30.928 - 30.04) * 111.19508 * (104.993 - 103.0037) * 111.19508 * math.cos(math.radians(30.484))
    area_hull = convex_hull_area_km2(b0["latitude"].to_numpy(), b0["longitude"].to_numpy())

    # Inspect frozen_sampling_sequences.csv to get ACTUAL median NN distance of selected sites!
    fseq = pd.read_csv(BASE_EST / "UQInputs" / "frozen_sampling_sequences.csv")
    bank_coords = {}
    for b in [0, 1, 2]:
        df_b = pd.read_csv(BASE_EST / "UQInputs" / f"bank{b}_candidate_features.csv")
        bank_coords[b] = df_b[["latitude", "longitude"]].to_numpy(float)

    # Also compute actual median NN distance among the N candidates for each N!
    cand_nn_by_N = {}
    for N in [1000, 2000, 4000, 8000, 16000]:
        # First N candidates in bank 0..2? Let's verify how candidate subsets are defined!
        nns = []
        for b in [0, 1, 2]:
            # Sample subset of size N from bank coords (or check exact indices in fseq)
            pts = bank_coords[b][:N]
            if N <= 4000:
                nns.append(median_nn_km(pts))
            else:
                # Use KDTree on local xy for speed
                from scipy.spatial import cKDTree
                xy = local_xy_km(pts[:, 0], pts[:, 1])
                tree = cKDTree(xy)
                dists, _ = tree.query(xy, k=2)
                nns.append(float(np.median(dists[:, 1])))
        cand_nn_by_N[N] = float(np.mean(nns))

    # Inspect fseq prefix sequences (length 400) & compute selected median NN for each (N, k)
    nn_prim_map, nn_base_map = {}, {}
    spread_prim_map, spread_base_map = {}, {}
    overlap_map = {}
    for N, grp in fseq.groupby("candidate_pool_size"):
        N = int(N)
        for k in [10, 25, 49, 100, 200, 400]:
            p_nns, b_nns, p_sp, b_sp, ovs = [], [], [], [], []
            for bank in sorted(grp["bank"].unique()):
                sub_b = grp[grp["bank"] == bank]
                row_p = sub_b[sub_b["method"].isin(["information_coverage_route", "field_coverage_route"])]
                row_c = sub_b[sub_b["method"] == "coverage_route"]
                if len(row_p) and len(row_c):
                    idx_p = json.loads(row_p.iloc[0]["selection_indices"])[:k]
                    idx_c = json.loads(row_c.iloc[0]["selection_indices"])[:k]
                    coords_p = bank_coords[int(bank)][idx_p]
                    coords_c = bank_coords[int(bank)][idx_c]
                    p_nns.append(median_nn_km(coords_p))
                    b_nns.append(median_nn_km(coords_c))
                    xy_p = local_xy_km(coords_p[:, 0], coords_p[:, 1])
                    xy_c = local_xy_km(coords_c[:, 0], coords_c[:, 1])
                    p_sp.append(float(np.mean(np.linalg.norm(xy_p, axis=1))))
                    b_sp.append(float(np.mean(np.linalg.norm(xy_c, axis=1))))
                    ovs.append(len(set(idx_p) & set(idx_c)) / len(idx_p))
            if p_nns:
                nn_prim_map[(N, k)] = float(np.mean(p_nns))
                nn_base_map[(N, k)] = float(np.mean(b_nns))
                spread_prim_map[(N, k)] = float(np.mean(p_sp))
                spread_base_map[(N, k)] = float(np.mean(b_sp))
                overlap_map[(N, k)] = float(np.mean(ovs))

    L_cd = 10.0  # km
    df30["d_geom_km"] = np.sqrt(area_hull / df30["budget"])
    df30["d_geom_over_L"] = df30["d_geom_km"] / L_cd
    df30["d_cand_nn_km"] = df30["candidate_pool_size"].map(cand_nn_by_N)
    df30["d_prim_nn_km"] = [nn_prim_map.get((int(r.candidate_pool_size), int(r.budget)), np.nan) for r in df30.itertuples()]
    df30["d_base_nn_km"] = [nn_base_map.get((int(r.candidate_pool_size), int(r.budget)), np.nan) for r in df30.itertuples()]
    df30["d_prim_nn_over_L"] = df30["d_prim_nn_km"] / L_cd
    df30["d_base_nn_over_L"] = df30["d_base_nn_km"] / L_cd
    df30["spread_prim_km"] = [spread_prim_map.get((int(r.candidate_pool_size), int(r.budget)), np.nan) for r in df30.itertuples()]
    df30["spread_base_km"] = [spread_base_map.get((int(r.candidate_pool_size), int(r.budget)), np.nan) for r in df30.itertuples()]
    df30["site_overlap_frac"] = [overlap_map.get((int(r.candidate_pool_size), int(r.budget)), np.nan) for r in df30.itertuples()]

    # Also inspect bank0_coverage.npz cell count & typical cells per candidate
    with np.load(BASE_EST / "UQInputs" / "bank0_coverage.npz") as cov0:
        cov_n_cells = len(cov0["weights"])
        cov_indptr = cov0["indptr"]
        cov_lengths = np.diff(cov_indptr)
        cov_weights = cov0["weights"]
        cov_total_w = float(cov_weights.sum())

    # Equal-cost 18 designs (CNY 500/site) from Figure_3_Source_Data.txt
    f3_path = BASE_NC / "FigureInputs" / "Main_Figures" / "Figure_2_Source_Data.txt"
    with open(f3_path, "r", encoding="utf-8") as f:
        lines3 = f.readlines()
    h3 = next(i for i, ln in enumerate(lines3) if ln.startswith("bank,candidate_pool_size,"))
    df3_ind = pd.read_csv(StringIO("".join(lines3[h3:])))
    # Pivot primary vs baseline J for each (bank, N, ref_n)
    p3 = df3_ind[df3_ind.method == "information_coverage_route"].set_index(["bank", "candidate_pool_size", "reference_n"])
    c3 = df3_ind[df3_ind.method == "coverage_route"].set_index(["bank", "candidate_pool_size", "reference_n"])
    eq18 = pd.DataFrame({
        "N": p3.index.get_level_values("candidate_pool_size"),
        "ref_n": p3.index.get_level_values("reference_n"),
        "n_prim": p3["n_sampled"].to_numpy(),
        "J_red_pct": (1.0 - p3["integrated_variance"].to_numpy() / c3["integrated_variance"].to_numpy()) * 100.0,
    })
    eq18_grp = eq18.groupby(["N", "ref_n"], as_index=False).agg(
        n_prim=("n_prim", "mean"), J_red_pct=("J_red_pct", "mean")
    )
    eq18_grp["k_over_N"] = eq18_grp["n_prim"] / eq18_grp["N"]
    eq18_grp["d_geom_over_L"] = np.sqrt(area_hull / eq18_grp["n_prim"]) / L_cd

    return {
        "df30": df30,
        "eq18": eq18_grp,
        "area_bbox_km2": area_bbox,
        "area_hull_km2": area_hull,
        "cov_n_cells": cov_n_cells,
        "cov_med_cells_per_cand": float(np.median(cov_lengths)),
        "cov_total_w": cov_total_w,
        "fseq_cols": fseq.columns.tolist(),
    }


# =====================================================================
# 3. CHENGDU 2024 PRESCREENED 6-BLOCK REPLAY (85 SITES, 65-76 CANDS)
# =====================================================================
def analyze_chengdu_prescreened():
    ev = pd.read_csv(BASE_EST / "ReplayAudit" / "evaluator_2024_truth.csv")
    pub = pd.read_csv(BASE_EST / "OriginalProcessed" / "point_planning_scores.csv")
    pub24 = pub[pub.sampling_year == 2024].sort_values("spatial_point_id").reset_index(drop=True)
    ev_coords = pub24.loc[ev["candidate_index"].to_numpy(int), ["latitude", "longitude"]].to_numpy(float)
    area_85_hull = convex_hull_area_km2(ev_coords[:, 0], ev_coords[:, 1])
    nn_85 = median_nn_km(ev_coords)

    eq_sum = pd.read_csv(BASE_EST / "RecomputedReplay" / "historical_equal_count_summary.csv")
    eq_all = pd.read_csv(BASE_EST / "RecomputedReplay" / "historical_equal_count.csv")
    plans = pd.read_csv(BASE_EST / "ReplayAudit" / "frozen_empirical_sequences.csv")
    plans = plans[plans.scope == "empirical"].copy()
    plans["method"] = plans["method"].replace({"field_coverage_route": "information_coverage_route"})

    pub_coords = pub24[["latitude", "longitude"]].to_numpy(float)
    L_cd = 10.0

    rows = []
    for frac in [0.1, 0.2, 0.3, 0.5]:
        # Average n_sampled, pool_size, MSE across 6 blocks
        sub_p = eq_sum[(eq_sum.method == "information_coverage_route") & (eq_sum.budget_fraction == frac)].iloc[0]
        sub_c = eq_sum[(eq_sum.method == "coverage_route") & (eq_sum.budget_fraction == frac)].iloc[0]
        sub_r = eq_sum[(eq_sum.method == "random") & (eq_sum.budget_fraction == frac)].iloc[0]

        sub_blk = eq_all[(eq_all.method == "information_coverage_route") & (eq_all.budget_fraction == frac)]
        mean_n = float(sub_blk["n_sampled"].mean())
        mean_pool = float(sub_blk["pool_size"].mean())

        # Actual median NN distance among selected sites for primary & baseline
        nns_p, nns_c = [], []
        for blk, grp in plans.groupby("heldout_block"):
            pool_sz = int(eq_all[(eq_all.heldout_block == blk) & (eq_all.method == "coverage_route") & (eq_all.budget_fraction == frac)]["pool_size"].iloc[0])
            cnt = math.ceil(frac * pool_sz)
            rp = grp[grp.method == "information_coverage_route"]
            rc = grp[grp.method == "coverage_route"]
            if len(rp) and len(rc):
                sp = json.loads(rp.iloc[0]["selection_indices"])[:cnt]
                sc = json.loads(rc.iloc[0]["selection_indices"])[:cnt]
                nns_p.append(median_nn_km(pub_coords[sp]))
                nns_c.append(median_nn_km(pub_coords[sc]))

        rows.append({
            "budget_fraction": frac,
            "mean_n": mean_n,
            "mean_pool": mean_pool,
            "k_over_N": mean_n / mean_pool,
            "d_geom_km": math.sqrt(area_85_hull / mean_n),
            "d_geom_over_L": math.sqrt(area_85_hull / mean_n) / L_cd,
            "d_prim_nn_km": float(np.mean(nns_p)),
            "d_base_nn_km": float(np.mean(nns_c)),
            "d_prim_nn_over_L": float(np.mean(nns_p)) / L_cd,
            "mse_red_vs_cov_pct": (1.0 - float(sub_p.mse) / float(sub_c.mse)) * 100.0,
            "mse_red_vs_rand_pct": (1.0 - float(sub_p.mse) / float(sub_r.mse)) * 100.0,
        })

    return {
        "df": pd.DataFrame(rows),
        "area_85_hull_km2": area_85_hull,
        "nn_85_km": nn_85,
    }


# =====================================================================
# 4. BALTIMORE DEAD RUN (99 STATIONS, 6.05 km, L = 0.5 km)
# =====================================================================
def analyze_deadrun():
    f5_path = BASE_NC / "FigureInputs" / "Main_Figures" / "Figure_4_Source_Data.txt"
    with open(f5_path, "r", encoding="utf-8") as f:
        lines5 = f.readlines()
    from io import StringIO
    # Panel a-b (chainages of all 99 stations)
    h1 = next(i for i, ln in enumerate(lines5) if ln.startswith("SiteCode,Latitude,"))
    end1 = next(i for i in range(h1 + 1, len(lines5)) if lines5[i].startswith("["))
    df_st = pd.read_csv(StringIO("".join(lines5[h1:end1])))

    # Panel c (mean standardized MSE)
    h3 = next(i for i, ln in enumerate(lines5) if ln.startswith("kernel,method,n_sampled,"))
    end3 = next(i for i in range(h3 + 1, len(lines5)) if lines5[i].startswith("["))
    df_mse = pd.read_csv(StringIO("".join(lines5[h3:end3])))

    reach_km = (df_st["chainage_m"].max() - df_st["chainage_m"].min()) / 1000.0
    ch_sorted = np.sort(df_st["chainage_m"].to_numpy(float)) / 1000.0
    nn_all_km = float(np.median(np.minimum(np.r_[np.inf, np.diff(ch_sorted)], np.r_[np.diff(ch_sorted), np.inf])))
    L_dr = 0.5  # km

    # Also inspect fold0 selected stations for n=10 from panel a-b AND compute exact NN for n=10,20,30 via ExternalValidation if available
    ev_dir = BASE_EST / "ExternalValidation"
    # Check if selection sequences exist, otherwise compute median NN from external_validation.py logic
    # Quick check of actual selected chainages for fold0 n=10:
    p10 = df_st[df_st["role"] == "primary_selected"]["chainage_m"].to_numpy(float) / 1000.0
    b10 = df_st[df_st["role"] == "baseline_selected"]["chainage_m"].to_numpy(float) / 1000.0
    def nn_1d(x):
        s = np.sort(x)
        return float(np.median(np.minimum(np.r_[np.inf, np.diff(s)], np.r_[np.diff(s), np.inf])))

    # Re-run exact Dead Run selection for all 5 folds & n=10,20,30 to get exact mean median-NN spacing!
    hist_feat = pd.read_csv(ev_dir / "historical_site_features.csv")
    chain = hist_feat["chainage_m"].to_numpy(float)
    sids = hist_feat["SiteCode"].to_numpy(str)
    sig = hist_feat[[c for c in hist_feat.columns if c.startswith("signature_")]].to_numpy(float)
    spatial_k = np.exp(-0.5 * ((chain[:, None] - chain[None, :]) / 500.0) ** 2)
    env_k = np.exp(-np.sum((sig[:, None, :] - sig[None, :, :]) ** 2, axis=2) / 8.0)
    cov_k = 0.5 * spatial_k + 0.5 * env_k
    grid = np.arange(0.0, chain.max() + 25.0, 25.0)
    covers_all = np.abs(chain[:, None] - grid[None, :]) <= 100.0

    # Import choose logic cleanly
    nn_by_n = {10: {"prim": [], "base": []}, 20: {"prim": [], "base": []}, 30: {"prim": [], "base": []}}
    for fold in range(5):
        target = np.flatnonzero(hist_feat["fold"].to_numpy() == fold)
        cand = np.flatnonzero(hist_feat["fold"].to_numpy() != fold)
        for m_name, key in [("information_coverage_route", "prim"), ("coverage_route", "base")]:
            # Exact greedy loop from external_validation.py
            n = len(cand)
            diag = np.diag(cov_k)[cand].copy()
            cross = cov_k[np.ix_(target, cand)].copy()
            cond = cov_k[np.ix_(cand, cand)].copy()
            avail = np.ones(n, dtype=bool)
            covered = np.zeros(covers_all.shape[1], dtype=bool)
            c_chain = chain[cand]
            c_covers = covers_all[cand]
            c_ids = sids[cand]
            seq = []
            for _ in range(30):
                pool = np.flatnonzero(avail)
                gains = np.sum(c_covers[pool] & ~covered, axis=1)
                elig = pool[gains >= 0.9 * gains.max() - 1e-12]
                edge = max([0.0] + c_chain[seq].tolist())
                inc = 2.0 * np.maximum(c_chain - edge, 0.0) / 1000.0
                if m_name == "coverage_route":
                    pt = elig[np.lexsort((c_ids[elig], inc[elig]))[0]]
                else:
                    info = np.mean(cross[:, elig] ** 2, axis=0) / (diag[elig] + 0.25)
                    sl = elig[np.lexsort((c_ids[elig], -info))[:3]]
                    pt = sl[np.lexsort((c_ids[sl], inc[sl]))[0]]
                pt = int(pt)
                seq.append(pt)
                avail[pt] = False
                covered |= c_covers[pt]
                col = cond[:, pt].copy()
                den = diag[pt] + 0.25
                cross -= np.outer(cross[:, pt].copy(), col) / den
                cond -= np.outer(col, col) / den
                diag = np.maximum(np.diag(cond), 0.0).copy()
            for n_b in [10, 20, 30]:
                nn_by_n[n_b][key].append(nn_1d(c_chain[seq[:n_b]] / 1000.0))

    rows = []
    for n_b in [10, 20, 30]:
        mp = df_mse[(df_mse.method == "information_coverage_route") & (df_mse.n_sampled == n_b)].iloc[0]["standardized_mse"]
        mc = df_mse[(df_mse.method == "coverage_route") & (df_mse.n_sampled == n_b)].iloc[0]["standardized_mse"]
        mr = df_mse[(df_mse.method == "random") & (df_mse.n_sampled == n_b)].iloc[0]["standardized_mse"]
        rows.append({
            "n_sampled": n_b,
            "pool_size": 79.2,
            "k_over_N": n_b / 79.2,
            "d_geom_km": reach_km / n_b,
            "d_geom_over_L": (reach_km / n_b) / L_dr,
            "d_prim_nn_km": float(np.mean(nn_by_n[n_b]["prim"])),
            "d_base_nn_km": float(np.mean(nn_by_n[n_b]["base"])),
            "d_prim_nn_over_L": float(np.mean(nn_by_n[n_b]["prim"])) / L_dr,
            "d_base_nn_over_L": float(np.mean(nn_by_n[n_b]["base"])) / L_dr,
            "mse_red_vs_cov_pct": (1.0 - mp / mc) * 100.0,
            "mse_red_vs_rand_pct": (1.0 - mp / mr) * 100.0,
        })

    return {
        "df": pd.DataFrame(rows),
        "reach_km": reach_km,
        "nn_all_km": nn_all_km,
        "L_dr_km": L_dr,
    }


def main():
    print("Running Phase 0 Maturity Diagnostic...\n")
    hk = analyze_hk_correlation()
    cd_reg = analyze_chengdu_regional()
    cd_pre = analyze_chengdu_prescreened()
    dr = analyze_deadrun()

    print("=" * 72)
    print("1. HONG KONG EMPIRICAL RESIDUAL CORRELATION LENGTH (2023-2024, 81 stations)")
    print("=" * 72)
    print(hk["bins"].to_string(index=False))
    print(f"\n  Same-river pairs (n={hk['same_river_n']}, med d={hk['same_river_med_d']:.2f} km): mean r = {hk['same_river_mean_r']:.3f}")
    print(f"  Cross-river pairs (n={hk['cross_river_n']}, med d={hk['cross_river_med_d']:.2f} km): mean r = {hk['cross_river_mean_r']:.3f}")
    print(f"  Fit Exp (all pairs, c0*exp(-d/L)):       c0={hk['p_exp_all'][0]:.3f}, L={hk['p_exp_all'][1]:.2f} km")
    print(f"  Fit Gau (all pairs, c0*exp(-0.5(d/L)^2)): c0={hk['p_gau_all'][0]:.3f}, L={hk['p_gau_all'][1]:.2f} km")
    print(f"  Fit Exp (binned, weighted):              c0={hk['p_exp_bin'][0]:.3f}, L={hk['p_exp_bin'][1]:.2f} km (R^2={hk['r2_exp_bin']:.3f})")
    print(f"  Fit Gau (binned, weighted):              c0={hk['p_gau_bin'][0]:.3f}, L={hk['p_gau_bin'][1]:.2f} km (R^2={hk['r2_gau_bin']:.3f})")
    print(f"  Fit Exp+nugget/floor (all pairs):        c0={hk['p_exp_inf'][0]:.3f}, L={hk['p_exp_inf'][1]:.2f} km, c_inf={hk['p_exp_inf'][2]:.3f}")
    print(f"  Fit Exp (same-river pairs only):         c0={hk['p_exp_sr'][0]:.3f}, L={hk['p_exp_sr'][1]:.2f} km")
    print(f"  HK convex hull area = {hk['area_hk_hull_km2']:.1f} km^2; all-81 med NN = {hk['nn_all_81_km']:.2f} km")
    print(f"  HK 5-fold pred (n=13/64.8, k/N=20.1%):")
    print(f"    d_geom = sqrt(A/13) = {math.sqrt(hk['area_hk_hull_km2']/13):.2f} km")
    print(f"    d_NN(prim) = {hk['pred_nn_km']['information_coverage_route']:.2f} km, d_NN(cov) = {hk['pred_nn_km']['coverage_route']:.2f} km")
    print(f"    MSE red vs cov_route = {hk['hk_mse_red_vs_cov']:+.2f}%, RMSE red vs cov_route = {hk['hk_rmse_red_vs_cov']:+.2f}%")
    print(f"    MSE red vs random    = {hk['hk_mse_red_vs_rand']:+.2f}%, RMSE red vs random    = {hk['hk_rmse_red_vs_rand']:+.2f}%")
    print(f"  HK priority audits (boundary_route): {hk['hk_prio_nn']}")

    print("\n" + "=" * 72)
    print("2. CHENGDU REGIONAL 30 DESIGNS (N x k, L = 10 km)")
    print("=" * 72)
    print(f"  BBox area = {cd_reg['area_bbox_km2']:.1f} km^2; Convex hull area = {cd_reg['area_hull_km2']:.1f} km^2")
    print(f"  Coverage cells = {cd_reg['cov_n_cells']}, med cells/cand = {cd_reg['cov_med_cells_per_cand']:.1f}")
    cols_show = ["candidate_pool_size", "budget", "budget_fraction", "mean_variance_reduction_pct",
                 "d_geom_over_L", "d_prim_nn_over_L", "d_base_nn_over_L", "spread_prim_km", "spread_base_km", "site_overlap_frac"]
    print(cd_reg["df30"][cols_show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n  Check N=1000, k=400 specifically:")
    r_1k_400 = cd_reg["df30"][(cd_reg["df30"].candidate_pool_size == 1000) & (cd_reg["df30"].budget == 400)].iloc[0]
    print(f"    N=1000, k=400 (k/N=40%): J_red = {r_1k_400.mean_variance_reduction_pct:.2f}%, d_geom/L = {r_1k_400.d_geom_over_L:.2f}, d_prim_NN/L = {r_1k_400.d_prim_nn_over_L:.2f}, overlap = {r_1k_400.site_overlap_frac:.3f}")

    print("\n  Chengdu 18 equal-cost designs (grouped by N, ref_n):")
    print(cd_reg["eq18"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n" + "=" * 72)
    print("3. CHENGDU 2024 PRESCREENED 6-BLOCK REPLAY (85 sites, L = 10 km)")
    print("=" * 72)
    print(f"  85-site hull area = {cd_pre['area_85_hull_km2']:.1f} km^2; all-85 med NN = {cd_pre['nn_85_km']:.2f} km")
    print(cd_pre["df"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n" + "=" * 72)
    print("4. BALTIMORE DEAD RUN (99 sites, 6.05 km reach, L = 0.5 km)")
    print("=" * 72)
    print(f"  Reach = {dr['reach_km']:.2f} km; all-99 med NN = {dr['nn_all_km']:.3f} km; L = {dr['L_dr_km']:.2f} km")
    print(dr["df"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # =====================================================================
    # 5. UNIFIED DIAGNOSTIC FIGURE (4 PANELS)
    # =====================================================================
    # Use L_HK from binned exponential fit AND show sensitivity bar for Gaussian / floor-adjusted L_HK
    L_hk_exp = float(hk["p_exp_all"][1])
    L_hk_gau = float(hk["p_gau_all"][1])
    L_hk_inf = float(hk["p_exp_inf"][1])

    df30 = cd_reg["df30"]
    df_pre = cd_pre["df"]
    df_dr = dr["df"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), dpi=220)
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})

    # --- Panel A: Gain vs d_geom / L (original Phase 0 proposal) ---
    ax = axes[0, 0]
    cmap_N = {1000: "#9ecae1", 2000: "#6baed6", 4000: "#4292c6", 8000: "#2171b5", 16000: "#08306b"}
    for N, grp in df30.groupby("candidate_pool_size"):
        ax.plot(grp["d_geom_over_L"], grp["mean_variance_reduction_pct"], "-o",
                color=cmap_N[N], ms=5.5, lw=1.4, label=f"CD reg N={N//1000}k (model J)")
    ax.plot(df_pre["d_geom_over_L"], df_pre["mse_red_vs_cov_pct"], "-s", color="#d95f02",
            ms=7, lw=2.0, label="CD 2024 prescreened (meas. MSE)")
    ax.plot(df_dr["d_geom_over_L"], df_dr["mse_red_vs_cov_pct"], "-^", color="#1b9e77",
            ms=8, lw=2.0, label="Baltimore Dead Run (meas. MSE)")
    # HK point (show Exp L_HK with horizontal sensitivity whisker to Gau & Exp+floor)
    hk_d_geom = math.sqrt(hk["area_hk_hull_km2"] / 13.0)
    hk_x_exp = hk_d_geom / L_hk_exp
    hk_x_gau = hk_d_geom / L_hk_gau
    hk_x_inf = hk_d_geom / L_hk_inf
    ax.errorbar([hk_x_exp], [hk["hk_mse_red_vs_cov"]],
                xerr=[[max(0, hk_x_exp - min(hk_x_exp, hk_x_gau, hk_x_inf))],
                      [max(0, max(hk_x_exp, hk_x_gau, hk_x_inf) - hk_x_exp)]],
                fmt="*", color="#e7298a", ms=12, capsize=4, elinewidth=1.5,
                label=f"Hong Kong 5-fold (meas. MSE, L={L_hk_exp:.1f} km)")
    ax.axhline(0, color="#666666", ls="--", lw=0.9)
    ax.axvline(1.0, color="#999999", ls=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("Geometric spacing / correlation length  ($d_{\\mathrm{geom}} / L$)")
    ax.set_ylabel("Reduction vs coverage+route (%)")
    ax.set_title("a   Gain vs geometric $d_s / L$ (exposes $N$-splitting in Chengdu)", loc="left", fontweight="bold")
    ax.legend(fontsize=7.3, frameon=False, ncol=1, loc="upper left")
    ax.set_ylim(-10, 85)

    # --- Panel B: Gain vs ACTUAL median NN spacing of selected sites / L ---
    ax = axes[0, 1]
    for N, grp in df30.groupby("candidate_pool_size"):
        ax.plot(grp["d_prim_nn_over_L"], grp["mean_variance_reduction_pct"], "-o",
                color=cmap_N[N], ms=5.5, lw=1.4, label=f"CD reg N={N//1000}k")
    ax.plot(df_pre["d_prim_nn_over_L"], df_pre["mse_red_vs_cov_pct"], "-s", color="#d95f02",
            ms=7, lw=2.0, label="CD 2024 prescreened")
    ax.plot(df_dr["d_prim_nn_over_L"], df_dr["mse_red_vs_cov_pct"], "-^", color="#1b9e77",
            ms=8, lw=2.0, label="Baltimore Dead Run")
    hk_nn = hk["pred_nn_km"]["information_coverage_route"]
    ax.errorbar([hk_nn / L_hk_exp], [hk["hk_mse_red_vs_cov"]],
                xerr=[[max(0, hk_nn/L_hk_exp - min(hk_nn/L_hk_exp, hk_nn/L_hk_gau, hk_nn/L_hk_inf))],
                      [max(0, max(hk_nn/L_hk_exp, hk_nn/L_hk_gau, hk_nn/L_hk_inf) - hk_nn/L_hk_exp)]],
                fmt="*", color="#e7298a", ms=12, capsize=4, elinewidth=1.5, label="Hong Kong 5-fold")
    ax.axhline(0, color="#666666", ls="--", lw=0.9)
    ax.axvline(1.0, color="#999999", ls=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("Actual selected median NN spacing / $L$  ($d_{\\mathrm{NN}} / L$)")
    ax.set_ylabel("Reduction vs coverage+route (%)")
    ax.set_title("b   Gain vs actual selected $d_{\\mathrm{NN}} / L$", loc="left", fontweight="bold")
    ax.set_ylim(-10, 85)

    # --- Panel C: Gain vs Sampling Fraction k / N (Candidate-pool selection pressure!) ---
    ax = axes[1, 0]
    for N, grp in df30.groupby("candidate_pool_size"):
        ax.plot(grp["budget_fraction"] * 100.0, grp["mean_variance_reduction_pct"], "-o",
                color=cmap_N[N], ms=5.5, lw=1.4, label=f"CD reg N={N//1000}k")
    ax.plot(df_pre["k_over_N"] * 100.0, df_pre["mse_red_vs_cov_pct"], "-s", color="#d95f02",
            ms=7, lw=2.0, label="CD 2024 prescreened")
    ax.plot(df_dr["k_over_N"] * 100.0, df_dr["mse_red_vs_cov_pct"], "-^", color="#1b9e77",
            ms=8, lw=2.0, label="Baltimore Dead Run")
    ax.plot([13.0 / 64.8 * 100.0], [hk["hk_mse_red_vs_cov"]], "*", color="#e7298a",
            ms=13, label="Hong Kong 5-fold (20.1%)")
    ax.axhline(0, color="#666666", ls="--", lw=0.9)
    ax.axvline(2.5, color="#cc4c02", ls=":", lw=1.1, label="k/N = 2.5% peak")
    ax.set_xscale("log")
    ax.set_xlabel("Sampling fraction of candidate pool  ($k / N$, %)")
    ax.set_ylabel("Reduction vs coverage+route (%)")
    ax.set_title("c   Gain vs selection fraction $k / N$ (peaks at 2.5%, collapses >10%)", loc="left", fontweight="bold")
    ax.legend(fontsize=7.3, frameon=False, ncol=2, loc="upper right")
    ax.set_ylim(-10, 85)

    # --- Panel D: Hong Kong Empirical Residual Correlogram ---
    ax = axes[1, 1]
    bdf = hk["bins"]
    ax.errorbar(bdf["d_mean"], bdf["mean_corr"], yerr=bdf["se_corr"], fmt="o", color="#2b8cbe",
                ms=6, capsize=3, lw=1.3, label="Binned residual corr. (±1 SE)")
    d_grid = np.linspace(0.05, 40.0, 200)
    ax.plot(d_grid, hk["p_exp_all"][0] * np.exp(-d_grid / L_hk_exp), "-", color="#e7298a", lw=1.8,
            label=f"Exp fit (all pairs): $c_0$={hk['p_exp_all'][0]:.2f}, $L$={L_hk_exp:.1f} km")
    ax.plot(d_grid, hk["p_gau_all"][0] * np.exp(-0.5 * (d_grid / L_hk_gau) ** 2), "--", color="#756bb1", lw=1.5,
            label=f"Gau fit (all pairs): $c_0$={hk['p_gau_all'][0]:.2f}, $L$={L_hk_gau:.1f} km")
    ax.plot(d_grid, hk["p_exp_inf"][2] + hk["p_exp_inf"][0] * np.exp(-d_grid / L_hk_inf), ":", color="#1b9e77", lw=1.6,
            label=f"Exp+floor: $c_\\infty$={hk['p_exp_inf'][2]:.2f}, $L$={L_hk_inf:.1f} km")
    ax.axhline(0, color="#666666", ls="--", lw=0.8)
    ax.set_xlabel("Inter-station great-circle distance (km)")
    ax.set_ylabel("Empirical residual correlation (2023–2024)")
    ax.set_title("d   Hong Kong residual spatial correlation (81 stations, 3,240 pairs)", loc="left", fontweight="bold")
    ax.legend(fontsize=7.6, frameon=False, loc="upper right")
    ax.set_xlim(0, 38)
    ax.set_ylim(-0.05, 0.72)

    fig.tight_layout(pad=1.6)
    fig_path = OUT_DIR / "phase0_maturity_diagnostic.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)
    print(f"\nSaved diagnostic figure: {fig_path}")

    # Save machine-readable summary JSON
    summary = {
        "hk": {
            "L_exp_all_km": L_hk_exp,
            "L_gau_all_km": L_hk_gau,
            "L_exp_floor_km": L_hk_inf,
            "c_inf": float(hk["p_exp_inf"][2]),
            "L_same_river_km": float(hk["p_exp_sr"][1]),
            "r2_exp_bin": hk["r2_exp_bin"],
            "area_hull_km2": hk["area_hk_hull_km2"],
            "nn_all_81_km": hk["nn_all_81_km"],
            "pred_n": 13,
            "pred_pool": 64.8,
            "pred_d_geom_km": hk_d_geom,
            "pred_d_nn_prim_km": hk_nn,
            "mse_red_vs_cov_pct": hk["hk_mse_red_vs_cov"],
            "rmse_red_vs_cov_pct": hk["hk_rmse_red_vs_cov"],
            "mse_red_vs_rand_pct": hk["hk_mse_red_vs_rand"],
            "rmse_red_vs_rand_pct": hk["hk_rmse_red_vs_rand"],
        },
        "chengdu_regional_N1k_k400": {
            "J_red_pct": float(r_1k_400.mean_variance_reduction_pct),
            "d_geom_over_L": float(r_1k_400.d_geom_over_L),
            "d_prim_nn_over_L": float(r_1k_400.d_prim_nn_over_L),
            "site_overlap_frac": float(r_1k_400.site_overlap_frac),
        },
        "chengdu_prescreened": df_pre.to_dict(orient="records"),
        "deadrun": df_dr.to_dict(orient="records"),
    }
    (OUT_DIR / "phase0_diagnostic_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
