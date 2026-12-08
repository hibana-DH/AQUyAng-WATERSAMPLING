"""Phase 1: Training-Only Prediction-Interval Calibration for Hong Kong & Baltimore Dead Run.

Directly mirrors Chengdu's split-conformal normalized-error-quantile protocol
(strengthen_validation.py) with ZERO evaluation-period leakage:
1. Hong Kong (81 stations, 2023-2024 training -> 2025 held-out test, 5 spatial folds):
   - Direct conditional Gaussian predictive SD from the shrunk 2023-2024 covariance.
   - Training-only leave-one-year-out (2023 <-> 2024) normalized error quantiles (90%, 95%).
   - Evaluates coverage, width, width ratio, and proper interval score on 2025.
2. Baltimore Dead Run (99 stations, 2 historical surveys -> 4 held-out campaigns, 4 ions, n=10,20,30):
   - Direct conditional GP predictive SD from the exact historical_signature kernel + noise=0.25.
   - Training-only calibration tested under TWO leak-free historical protocols:
     (a) Historical leave-one-survey-out (2014-09-19 <-> 2015-05-06, temporal + spatial)
     (b) Historical 5-fold spatial CV within the two historical surveys (mirroring Chengdu 2023)
   - Evaluates coverage, width, width ratio, and proper interval score on the 4 held-out campaigns,
     stratified by n = 10, 20, 30 and by method (information_coverage_route, coverage_route, random).
3. Also loads Chengdu's archived calibrated_interval_summary.csv for direct 3-city comparison.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

BASE_NC = Path(__file__).resolve().parents[1]
BASE_EST = BASE_NC / "Code_Data" / "Data"
HK_ROOT = BASE_NC / "Hong_Kong_Validation"
OUT_DIR = BASE_NC / "RecomputedDiagnostics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HK_ROOT / "03_analysis"))
import design as hk_design
import spatial_prediction as hk_sp

NOMINAL = (0.90, 0.95)
Z_NORM = {p: NormalDist().inv_cdf((1.0 + p) / 2.0) for p in NOMINAL}


def conformal_quantile(scores: np.ndarray, p: float) -> float:
    order = np.sort(scores[np.isfinite(scores)])
    rank = min(len(order), math.ceil((len(order) + 1) * p))
    return float(order[rank - 1])


def interval_metrics(errors_abs: np.ndarray, sd: np.ndarray, q: float, p: float) -> dict:
    hw = q * sd
    cov = float(np.mean(errors_abs <= hw))
    width = float(np.mean(2.0 * hw))
    miss = np.maximum(errors_abs - hw, 0.0)
    iscore = float(np.mean(2.0 * hw + (2.0 / (1.0 - p)) * miss))
    return {"coverage": cov, "mean_width": width, "interval_score": iscore}


# =====================================================================
# 1. HONG KONG INTERVAL CALIBRATION (2023-2024 -> 2025)
# =====================================================================
def run_hk_calibration():
    train, test = hk_design.load_data()
    ids = np.sort(train.station.unique())
    fold_ids = hk_sp.station_folds(ids)
    meta = test.loc[:, ["station", "river", "zone", "latitude", "longitude"]].drop_duplicates().set_index("station").loc[ids].reset_index()

    def train_cov_sub(df_sub, priors_sub):
        df_sub = df_sub.copy()
        df_sub["residual"] = df_sub.z - hk_design.attach_prior(df_sub, priors_sub)
        mat = df_sub.pivot(index=["year", "month"], columns="station", values="residual").reindex(columns=ids)
        centered = mat.subtract(mat.mean(axis=0)).fillna(0.0).to_numpy()
        emp = centered.T @ centered / (len(centered) - 1)
        cov = 0.5 * emp + 0.5 * np.diag(np.diag(emp))
        cov += np.eye(len(ids)) * 1e-8
        return cov

    def cond_pred_and_sd(selected, targets, cov, target_prior, audited_values, audited_prior):
        if not len(selected):
            pred = target_prior.copy()
            sd = np.sqrt(np.maximum(np.diag(cov)[targets], 1e-12))
            return pred, sd
        K_ss = cov[np.ix_(selected, selected)]
        K_st = cov[np.ix_(selected, targets)]
        coefs = np.linalg.solve(K_ss, K_st)
        pred = target_prior + (audited_values - audited_prior) @ coefs
        cond_var = np.maximum(np.diag(cov)[targets] - np.sum(K_st * coefs, axis=0), 1e-12)
        return pred, np.sqrt(cond_var)

    # --- Step 1A: Training-only Leave-One-Year-Out (2023 <-> 2024) calibration scores ---
    policies_cal = ("information_coverage_route", "coverage_route", "history")
    loyo_scores = {pol: [] for pol in policies_cal}
    for held_year in (2023, 2024):
        cal_df = train[train.year != held_year].copy()
        val_df = train[train.year == held_year].copy()
        # Note: fitted_priors asserts year <= 2024
        priors_cal = hk_design.fitted_priors(cal_df, ids)
        cov_cal = train_cov_sub(cal_df, priors_cal)
        val_obs = val_df.pivot(index="month", columns="station", values="z").reindex(index=range(1, 13), columns=ids).to_numpy()
        val_prior = np.stack([priors_cal[(m - 1) // 3 + 1].to_numpy() for m in range(1, 13)])

        for fold in range(1, 6):
            targets = np.flatnonzero(fold_ids.to_numpy() == fold)
            pool = np.flatnonzero(fold_ids.to_numpy() != fold)
            geo = hk_design.Geography(meta.iloc[pool].reset_index(drop=True))
            budget = math.ceil(len(pool) / 5)
            for pol in policies_cal:
                chosen, _, _ = hk_sp.select(geo, pool, targets, cov_cal, pol, 0, fold, budget)
                # Handle any missing month observation gracefully
                for m_idx in range(12):
                    obs_t = val_obs[m_idx, targets]
                    obs_s = val_obs[m_idx, chosen]
                    # If any audited station missing in that training month, restrict to observed audited
                    ok_s = np.isfinite(obs_s)
                    ch_m = chosen[ok_s]
                    pred_m, sd_m = cond_pred_and_sd(
                        ch_m, targets, cov_cal,
                        val_prior[m_idx:m_idx+1, targets],
                        val_obs[m_idx:m_idx+1, ch_m],
                        val_prior[m_idx:m_idx+1, ch_m],
                    )
                    err = np.abs(obs_t - pred_m[0])
                    ok_t = np.isfinite(err)
                    loyo_scores[pol].extend((err[ok_t] / sd_m[ok_t]).tolist())

    hk_quantiles = {}
    for pol in policies_cal:
        arr = np.asarray(loyo_scores[pol], float)
        hk_quantiles[pol] = {
            "n_scores": len(arr),
            "median_norm_err": float(np.median(arr)),
            **{f"q_{int(p*100)}": conformal_quantile(arr, p) for p in NOMINAL},
            **{f"ratio_{int(p*100)}": conformal_quantile(arr, p) / Z_NORM[p] for p in NOMINAL},
        }

    # --- Step 1B: Evaluate on held-out 2025 (12 months x 81 stations = 972 station-months) ---
    priors_full = hk_design.fitted_priors(train, ids)
    cov_full = hk_sp.train_covariance(train, priors_full, ids)
    test_obs = test.pivot(index="month", columns="station", values="z").loc[range(1, 13), ids].to_numpy()
    test_prior = np.stack([priors_full[(m - 1) // 3 + 1].to_numpy() for m in range(1, 13)])

    eval_rows = []
    monthly_cov_rows = []
    for pol in ("information_coverage_route", "coverage_route", "history", "maximin", "random"):
        # Use same-policy LOYO quantile (or primary's for maximin/random as matched calibration)
        cal_key = pol if pol in hk_quantiles else "information_coverage_route"
        reps = 32 if pol == "random" else 1
        all_err_abs, all_sd, all_months = [], [], []
        for fold in range(1, 6):
            targets = np.flatnonzero(fold_ids.to_numpy() == fold)
            pool = np.flatnonzero(fold_ids.to_numpy() != fold)
            geo = hk_design.Geography(meta.iloc[pool].reset_index(drop=True))
            budget = math.ceil(len(pool) / 5)
            for rep in range(reps):
                chosen, _, _ = hk_sp.select(geo, pool, targets, cov_full, pol, rep, fold, budget)
                pred, sd = cond_pred_and_sd(chosen, targets, cov_full, test_prior[:, targets],
                                            test_obs[:, chosen], test_prior[:, chosen])
                err_abs = np.abs(test_obs[:, targets] - pred)
                sd_mat = np.broadcast_to(sd[None, :], err_abs.shape)
                all_err_abs.append(err_abs)
                all_sd.append(sd_mat)
                all_months.append(np.repeat(np.arange(1, 13)[:, None], len(targets), axis=1))
        err_flat = np.concatenate([a.ravel() for a in all_err_abs])
        sd_flat = np.concatenate([a.ravel() for a in all_sd])
        mon_flat = np.concatenate([a.ravel() for a in all_months])
        for p in NOMINAL:
            q_dir = Z_NORM[p]
            q_cal = hk_quantiles[cal_key][f"q_{int(p*100)}"]
            for label, q in (("direct_Gaussian", q_dir), ("historical_LOYO_calibration", q_cal)):
                m = interval_metrics(err_flat, sd_flat, q, p)
                # Month-level range across 12 months
                m_covs = [float(np.mean(err_flat[mon_flat == mm] <= q * sd_flat[mon_flat == mm])) for mm in range(1, 13)]
                eval_rows.append({
                    "city": "Hong_Kong",
                    "policy": pol,
                    "nominal": p,
                    "interval": label,
                    "q_multiplier": q,
                    "width_ratio_vs_direct": q / q_dir,
                    "actual_coverage": m["coverage"],
                    "min_month_cov": min(m_covs),
                    "max_month_cov": max(m_covs),
                    "mean_width": m["mean_width"],
                    "interval_score": m["interval_score"],
                })

    return hk_quantiles, pd.DataFrame(eval_rows)


# =====================================================================
# 2. BALTIMORE DEAD RUN INTERVAL CALIBRATION (2 hist -> 4 eval surveys)
# =====================================================================
def run_deadrun_calibration():
    ev_dir = BASE_EST / "ExternalValidation"
    raw_dir = ev_dir / "raw"
    VARIABLES = ["Chloride_1", "Fluoride_1", "Nitrate_nitrogen_1", "Sulfate_1"]
    DATES = ["2014-09-19", "2015-05-06", "2015-09-01", "2015-10-26", "2015-12-14", "2016-04-21"]

    sites = pd.read_csv(ev_dir / "historical_site_features.csv")
    vals = pd.read_csv(ev_dir / "measurement_audit.csv")
    wide = vals.loc[vals.included].pivot(index=["date", "SiteCode"], columns="VariableCode", values="DataValue")[VARIABLES]

    chain = sites["chainage_m"].to_numpy(float)
    sids = sites["SiteCode"].to_numpy(str)
    sig = sites[[f"signature_{v}" for v in VARIABLES]].to_numpy(float)
    mean_hist = sites[[f"history_mean_{v}" for v in VARIABLES]].to_numpy(float)
    scale_hist = sites[[f"history_scale_{v}" for v in VARIABLES]].to_numpy(float)[0]  # constant per ion

    spatial_k = np.exp(-0.5 * ((chain[:, None] - chain[None, :]) / 500.0) ** 2)
    env_k = np.exp(-np.sum((sig[:, None, :] - sig[None, :, :]) ** 2, axis=2) / 8.0)
    cov_full = 0.5 * spatial_k + 0.5 * env_k
    grid = np.arange(chain.min(), chain.max() + 0.01, 25.0)
    covers_all = np.abs(chain[:, None] - grid[None, :]) <= 100.0
    NOISE = 0.25

    def choose_dr(method, cov, candidate, target, seed):
        n = len(candidate)
        if method == "random":
            return np.random.default_rng(seed).permutation(n)[:30].tolist()
        c_chain = chain[candidate]
        c_covers = covers_all[candidate]
        c_ids = sids[candidate]
        diag = np.diag(cov)[candidate].copy()
        cross = cov[np.ix_(target, candidate)].copy()
        cond = cov[np.ix_(candidate, candidate)].copy()
        avail = np.ones(n, dtype=bool)
        covered = np.zeros(covers_all.shape[1], dtype=bool)
        seq = []
        for _ in range(30):
            pool = np.flatnonzero(avail)
            gains = np.sum(c_covers[pool] & ~covered, axis=1)
            elig = pool[gains >= 0.9 * gains.max() - 1e-12]
            edge = max([0.0] + c_chain[seq].tolist())
            inc = 2.0 * np.maximum(c_chain - edge, 0.0) / 1000.0
            if method == "coverage_route":
                pt = elig[np.lexsort((c_ids[elig], inc[elig]))[0]]
            else:
                info = np.mean(cross[:, elig] ** 2, axis=0) / (diag[elig] + NOISE)
                sl = elig[np.lexsort((c_ids[elig], -info))[:3]]
                pt = sl[np.lexsort((c_ids[sl], inc[sl]))[0]]
            pt = int(pt)
            seq.append(pt)
            avail[pt] = False
            covered |= c_covers[pt]
            col = cond[:, pt].copy()
            den = diag[pt] + NOISE
            cross -= np.outer(cross[:, pt].copy(), col) / den
            cond -= np.outer(col, col) / den
            diag = np.maximum(np.diag(cond), 0.0).copy()
        return seq

    def krige_err_and_sd(cov, chosen, target, residual_mat, ion_indices):
        n = len(chosen)
        gram = cov[np.ix_(chosen, chosen)] + NOISE * np.eye(n)
        K_ts = cov[np.ix_(target, chosen)]
        # Prediction
        alpha = np.linalg.solve(gram, residual_mat[chosen][:, ion_indices])
        pred_z = K_ts @ alpha
        err_abs = np.abs(pred_z - residual_mat[target][:, ion_indices])
        # Exact GP conditional predictive SD on standardized scale
        W = np.linalg.solve(gram, K_ts.T).T
        cond_var = np.maximum(np.diag(cov)[target] - np.sum(K_ts * W, axis=1), 0.0) + NOISE
        sd_z = np.sqrt(cond_var)[:, None] * np.ones((1, len(ion_indices)))
        return err_abs, sd_z

    # --- Protocol A: Historical Leave-One-Survey-Out (DATES[0] <-> DATES[1], 3 shared ions: Cl, F, SO4) ---
    shared_ions = [0, 1, 3]
    a0 = wide.loc[DATES[0]].reindex(sites.SiteCode).to_numpy(float)
    a1 = wide.loc[DATES[1]].reindex(sites.SiteCode).to_numpy(float)
    loso_scores = {(m, nb): [] for m in ("information_coverage_route", "coverage_route") for nb in (10, 20, 30)}
    for train_arr, val_arr in [(a0, a1), (a1, a0)]:
        # Use single-survey site mean & scale on shared ions (zero cross-survey leakage!)
        m_tr = train_arr[:, shared_ions]
        sc_tr = np.nanstd(m_tr, axis=0)
        sig_tr = (m_tr - np.nanmean(m_tr, axis=0)) / np.maximum(sc_tr, 1e-12)
        env_tr = np.exp(-np.sum((sig_tr[:, None, :] - sig_tr[None, :, :]) ** 2, axis=2) / 6.0)  # 2*3 ions
        cov_tr = 0.5 * spatial_k + 0.5 * env_tr
        res_val = np.zeros_like(val_arr)
        res_val[:, shared_ions] = (val_arr[:, shared_ions] - m_tr) / sc_tr
        valid = np.isfinite(res_val[:, shared_ions]).all(1)
        for fold in range(5):
            cand = np.flatnonzero(valid & sites.fold.ne(fold).to_numpy())
            targ = np.flatnonzero(valid & sites.fold.eq(fold).to_numpy())
            for m in ("information_coverage_route", "coverage_route"):
                seq = cand[choose_dr(m, cov_tr, cand, targ, 42)]
                for nb in (10, 20, 30):
                    e_abs, sd_z = krige_err_and_sd(cov_tr, seq[:nb], targ, res_val, shared_ions)
                    loso_scores[(m, nb)].extend((e_abs / sd_z).ravel().tolist())

    # --- Protocol B: Historical 5-fold spatial CV within DATES[0..1] (mirrors Chengdu 2023) ---
    spatial_hist_scores = {(m, nb): [] for m in ("information_coverage_route", "coverage_route") for nb in (10, 20, 30)}
    for d_idx, (arr_h, ions_h) in enumerate([(a0, shared_ions), (a1, [0, 1, 2, 3])]):
        res_h = (arr_h - mean_hist) / scale_hist
        valid = np.isfinite(res_h[:, ions_h]).all(1)
        for fold in range(5):
            cand = np.flatnonzero(valid & sites.fold.ne(fold).to_numpy())
            targ = np.flatnonzero(valid & sites.fold.eq(fold).to_numpy())
            for m in ("information_coverage_route", "coverage_route"):
                seq = cand[choose_dr(m, cov_full, cand, targ, 42)]
                for nb in (10, 20, 30):
                    e_abs, sd_z = krige_err_and_sd(cov_full, seq[:nb], targ, res_h, ions_h)
                    spatial_hist_scores[(m, nb)].extend((e_abs / sd_z).ravel().tolist())

    # Compute conformal quantiles for BOTH historical protocols (pooled across budgets & budget-specific)
    dr_q = {}
    for proto_name, sc_dict in [("hist_LOSO", loso_scores), ("hist_spatialCV", spatial_hist_scores)]:
        dr_q[proto_name] = {}
        for m in ("information_coverage_route", "coverage_route"):
            for nb in (10, 20, 30):
                arr = np.asarray(sc_dict[(m, nb)], float)
                dr_q[proto_name][(m, nb)] = {
                    "n_scores": len(arr),
                    "q_90": conformal_quantile(arr, 0.90),
                    "q_95": conformal_quantile(arr, 0.95),
                    "ratio_90": conformal_quantile(arr, 0.90) / Z_NORM[0.90],
                    "ratio_95": conformal_quantile(arr, 0.95) / Z_NORM[0.95],
                }

    # --- Evaluate on 4 held-out evaluation campaigns (DATES[2:]), 4 ions, 5 folds, n = 10, 20, 30 ---
    eval_rows = []
    for m in ("information_coverage_route", "coverage_route", "random"):
        reps = 16 if m == "random" else 1
        bucket = {nb: {"err": [], "sd": [], "camp": []} for nb in (10, 20, 30)}
        for d_idx, date in enumerate(DATES[2:]):
            actual = wide.loc[date].reindex(sites.SiteCode).to_numpy(float)
            valid = np.isfinite(actual).all(1)
            residual = (actual - mean_hist) / scale_hist
            for fold in range(5):
                cand = np.flatnonzero(valid & sites.fold.ne(fold).to_numpy())
                targ = np.flatnonzero(valid & sites.fold.eq(fold).to_numpy())
                for rep in range(reps):
                    seq = cand[choose_dr(m, cov_full, cand, targ, 2026102201 + 10000 * d_idx + 100 * fold + rep)]
                    for nb in (10, 20, 30):
                        e_abs, sd_z = krige_err_and_sd(cov_full, seq[:nb], targ, residual, [0, 1, 2, 3])
                        bucket[nb]["err"].append(e_abs.ravel())
                        bucket[nb]["sd"].append(sd_z.ravel())
                        bucket[nb]["camp"].append(np.full(e_abs.size, d_idx))
        for nb in (10, 20, 30):
            err_flat = np.concatenate(bucket[nb]["err"])
            sd_flat = np.concatenate(bucket[nb]["sd"])
            camp_flat = np.concatenate(bucket[nb]["camp"])
            cal_key = (m, nb) if m != "random" else ("information_coverage_route", nb)
            for p in NOMINAL:
                q_dir = Z_NORM[p]
                q_loso = dr_q["hist_LOSO"][cal_key][f"q_{int(p*100)}"]
                q_sp = dr_q["hist_spatialCV"][cal_key][f"q_{int(p*100)}"]
                for label, q in [
                    ("direct_GP", q_dir),
                    ("historical_LOSO_calibration", q_loso),
                    ("historical_spatialCV_calibration", q_sp),
                ]:
                    met = interval_metrics(err_flat, sd_flat, q, p)
                    c_covs = [float(np.mean(err_flat[camp_flat == c] <= q * sd_flat[camp_flat == c])) for c in range(4)]
                    eval_rows.append({
                        "city": "Baltimore_DeadRun",
                        "method": m,
                        "n_sampled": nb,
                        "nominal": p,
                        "interval": label,
                        "q_multiplier": q,
                        "width_ratio_vs_direct": q / q_dir,
                        "actual_coverage": met["coverage"],
                        "min_camp_cov": min(c_covs),
                        "max_camp_cov": max(c_covs),
                        "mean_width": met["mean_width"],
                        "interval_score": met["interval_score"],
                    })

    return dr_q, pd.DataFrame(eval_rows)


def main():
    print("Running Phase 1: Hong Kong & Baltimore Interval Calibration...\n")
    hk_q, hk_df = run_hk_calibration()
    dr_q, dr_df = run_deadrun_calibration()

    print("=" * 78)
    print("1. HONG KONG CALIBRATION QUANTILES (2023-2024 LOYO, zero 2025 leakage)")
    print("=" * 78)
    for pol, info in hk_q.items():
        print(f"  {pol:28s}: n={info['n_scores']}, q90={info['q_90']:.3f} (x{info['ratio_90']:.2f}), q95={info['q_95']:.3f} (x{info['ratio_95']:.2f})")

    print("\n--- Hong Kong 2025 Held-Out Interval Performance (972 station-months) ---")
    print(hk_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 78)
    print("2. BALTIMORE DEAD RUN CALIBRATION QUANTILES (2014-2015 hist only)")
    print("=" * 78)
    for proto, sub in dr_q.items():
        print(f"  [{proto}]")
        for (m, nb), info in sub.items():
            print(f"    {m:28s} n={nb:2d}: n_sc={info['n_scores']:4d}, q90={info['q_90']:.3f} (x{info['ratio_90']:.2f}), q95={info['q_95']:.3f} (x{info['ratio_95']:.2f})")

    print("\n--- Baltimore Dead Run 4 Held-Out Campaigns Interval Performance ---")
    print(dr_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Load Chengdu archived summary for comparison
    cd_path = BASE_EST / "StrengthenedValidation" / "calibrated_interval_summary.csv"
    if cd_path.exists():
        cd_df = pd.read_csv(cd_path)
        print("\n" + "=" * 78)
        print("3. CHENGDU 2024 ARCHIVED CALIBRATION SUMMARY (for side-by-side reference)")
        print("=" * 78)
        print(cd_df[cd_df.method == "information_coverage_route"].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Save CSVs & JSON
    hk_df.to_csv(OUT_DIR / "phase1_hk_interval_calibration.csv", index=False)
    dr_df.to_csv(OUT_DIR / "phase1_deadrun_interval_calibration.csv", index=False)
    (OUT_DIR / "phase1_calibration_quantiles.json").write_text(
        json.dumps({
            "hk": hk_q,
            "deadrun": {proto: {f"{m}_n{nb}": v for (m, nb), v in sub.items()} for proto, sub in dr_q.items()},
        }, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved Phase 1 tables to {OUT_DIR}")


if __name__ == "__main__":
    main()
