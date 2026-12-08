"""Temporal and spatial holdout evaluation of the sampling rule at Dead Run.

Run ``--freeze`` once before computing comparisons, then run without arguments.
The archived CSVs are immutable inputs. All derived corrections are explicit.
"""
from __future__ import annotations

import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Data/ExternalValidation"
RAW = OUT / "raw"
VARIABLES = ["Chloride_1", "Fluoride_1", "Nitrate_nitrogen_1", "Sulfate_1"]
DATES = ["2014-09-19", "2015-05-06", "2015-09-01", "2015-10-26",
         "2015-12-14", "2016-04-21"]
PRIMARY = "information_coverage_route"
BASE = "coverage_route"
METHODS = [PRIMARY, BASE, "coverage_information_per_cost",
           "coverage_point_variance_route", "spatial_maximin", "random"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def save(name, data):
    pd.DataFrame(data).to_csv(OUT / name, index=False, encoding="utf-8-sig")


def freeze():
    if (OUT / "protocol.json").exists():
        raise RuntimeError("The external protocol already exists; it must not be replaced.")
    protocol = {
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "status": "Fixed after metadata inspection and before method comparisons",
        "paper_doi": "10.1029/2021WR031804",
        "repository": "https://www.hydroshare.org/resource/be7a2940f47442229a151c151c281c08/",
        "license": "CC BY 4.0",
        "dates": DATES, "history_dates": DATES[:2], "evaluation_dates": DATES[2:],
        "variables": VARIABLES,
        "site_rule": "Stream; DRSN-1 or DRSN followed by integers; chainage in site comments",
        "site_exclusions": "Letter suffix sites (piped flow/tributary mouths); wells; later short-reach campaigns",
        "measurement_rule": "QC 3, CensorCode nc, finite value >=0 and !=-9999; no detection-limit substitution",
        "training_support": "Sites with all four ions available in both historical surveys",
        "evaluation_support": "Historical support intersected with complete four-ion sites in each evaluation survey",
        "folds": "Five interleaved spatial holdouts: index modulo 5 after sorting historical sites by chainage then SiteCode",
        "candidate_rule": "All current eligible sites outside the heldout fold; target concentrations concealed",
        "budgets": [10, 20, 30], "methods": METHODS, "random_repetitions": 32,
        "seed": 2026102201,
        "primary_kernel": "0.5 exp(-distance_m^2/(2*500^2)) + 0.5 exp(-historical_signature_squared_distance/8)",
        "signature": "Mean of the two historical concentrations, standardized per ion by mean and SD across history-supported sites",
        "secondary_kernel": "Spatial RBF only, length 500 m; all comparisons reported",
        "noise_variance": .25,
        "prior_mean": "Site-specific two-survey historical mean for each ion",
        "response_scale": "SD of concentrations across the two historical surveys and history-supported sites, per ion",
        "information_targets": "Eligible heldout sites; equal weights",
        "coverage": "Union of +/-100 m chainage intervals, intersected with a fixed 25 m grid over the historical reach",
        "coverage_eligibility": .9, "information_shortlist": 3,
        "route_proxy": "Closed along-reach distance from chainage zero: 2*max(selected chainage); not road or monetary cost",
        "gain_cost_denominator": "1 + 0.1 * incremental route km",
        "selection_ties": "SiteCode ascending",
        "primary_endpoint": "Mean squared prediction error standardized by historical per-ion variance",
        "aggregation": "Equal weights for four ions and four heldout campaigns; site-weighted means across the five folds; ratios of means",
        "uncertainty_reporting": "Campaign-wise results and ranges; no independent-replicate confidence interval from nested folds",
        "feasibility": "Report support relative to coverage+route and fraction >=90%; do not delete infeasible results",
        "coordinate_issue": "DRSN90 positive longitude retained in raw file; coordinates not used in chainage model",
        "dictionary_issue": "Chloride_1 name corrected from erroneous Fluoride in source dictionary using code, resource description and paper",
        "interpretation": "External test of the sampling rule in a river-distance adaptation; not validation of Chengdu metal/carbon targets or real travel expenditure",
    }
    dump("protocol.json", protocol)
    dump("freeze_hashes.json", {
        "protocol_sha256": sha(OUT / "protocol.json"),
        "code_sha256_before_comparisons": sha(Path(__file__)),
        "raw_sha256": {p.name: sha(p) for p in sorted(RAW.iterdir()) if p.is_file()},
    })
    print("External protocol frozen.", flush=True)


def prepare():
    sites = pd.read_csv(RAW / "Sites_all.csv")
    values = pd.read_csv(RAW / "Synoptic_DataValues.csv")
    sites = sites.loc[sites.SiteType.eq("Stream") &
                      sites.SiteCode.str.fullmatch(r"DRSN(?:-1|\d+)")].copy()
    sites["chainage_m"] = sites.Comments.str.extract(r"(\d+(?:\.\d+)?)\s*m\s+upstream")[0].astype(float)
    sites.loc[sites.SiteCode.eq("DRSN-1"), "chainage_m"] = 0.
    assert sites.chainage_m.notna().all()
    assert sites.SiteCode.is_unique
    values["date"] = pd.to_datetime(values.LocalDateTime, format="%m/%d/%y %H:%M").dt.strftime("%Y-%m-%d")
    relevant = values.VariableCode.isin(VARIABLES) & values.date.isin(DATES)
    values = values.loc[relevant].copy()
    assert not values.duplicated(["date", "SiteCode", "VariableCode"]).any()
    values["included"] = (values.QualityControlLevelCode.eq(3) &
                          values.CensorCode.eq("nc") &
                          np.isfinite(values.DataValue) & values.DataValue.ge(0) &
                          values.SiteCode.isin(sites.SiteCode))
    save("measurement_audit.csv", values)
    wide = values.loc[values.included].pivot(
        index=["date", "SiteCode"], columns="VariableCode", values="DataValue")[VARIABLES]
    history_sites = sorted(set(wide.loc[DATES[0]].dropna(subset=[v for v in VARIABLES if v != "Nitrate_nitrogen_1"]).index) &
                           set(wide.loc[DATES[1]].dropna().index))
    sites = sites.loc[sites.SiteCode.isin(history_sites)].sort_values(
        ["chainage_m", "SiteCode"]).reset_index(drop=True)
    sites["fold"] = np.arange(len(sites)) % 5
    a = wide.loc[DATES[0]].reindex(sites.SiteCode).to_numpy()
    b = wide.loc[DATES[1]].reindex(sites.SiteCode).to_numpy()
    mean = np.nanmean(np.stack([a, b]), axis=0)
    scale = np.nanstd(np.vstack([a, b]), axis=0)
    assert (scale > 0).all()
    signature = (mean-mean.mean(0))/np.maximum(mean.std(0), 1e-12)
    for j, v in enumerate(VARIABLES):
        sites[f"history_mean_{v}"] = mean[:, j]
        sites[f"history_scale_{v}"] = scale[j]
        sites[f"signature_{v}"] = signature[:, j]
    save("historical_site_features.csv", sites)
    dump("data_dictionary.json", {
        "variables": {v: {"label": label, "unit": "mg/L",
                         "source_code": v} for v, label in zip(VARIABLES,
                         ["Chloride", "Fluoride", "Nitrate as N", "Sulfate"])},
        "chainage_m": "Distance upstream of DRKR, extracted from original site comments",
        "fold": "Historical chainage-sorted site index modulo 5",
        "prediction_scale": "Concentration divided by historical SD for the corresponding ion",
        "normalization": "Available historical site-specific means removed before kriging and restored for output; nitrate uses the second historical campaign",
        "source_anomalies": [
            "Variables.csv Chloride entries have an erroneous Fluoride label; raw values and codes retained.",
            "Sites_all.csv DRSN90 longitude is positive; no geographic coordinate used in this analysis.",
        ],
    })
    return sites, wide, mean, scale, signature


def choose(method, covariance, candidate, target, chain, covers, site_ids, seed):
    n = len(candidate)
    if method == "random":
        return np.random.default_rng(seed).permutation(n)[:30].tolist()
    diag = np.diag(covariance)[candidate].copy()
    cross = covariance[np.ix_(target, candidate)].copy()
    cond = covariance[np.ix_(candidate, candidate)].copy()
    available = np.ones(n, dtype=bool)
    covered = np.zeros(covers.shape[1], dtype=bool)
    seq = []
    for _ in range(30):
        pool = np.flatnonzero(available)
        gains = np.sum(covers[pool] & ~covered, axis=1)
        eligible = pool[gains >= .9*gains.max()-1e-12]
        edge = max([0.]+chain[seq].tolist())
        increment = 2*np.maximum(chain-edge, 0)/1000
        if method == "spatial_maximin":
            distance = (np.min(abs(chain[:, None]-chain[seq]), axis=1)
                        if seq else abs(chain-chain.min()))
            point = pool[np.lexsort((site_ids[pool], -distance[pool]))[0]]
        elif method == BASE:
            point = eligible[np.lexsort((site_ids[eligible], increment[eligible]))[0]]
        else:
            info = np.mean(cross[:, eligible]**2, axis=0)/(diag[eligible]+.25)
            if method == "coverage_information_per_cost":
                score = info/(1+.1*increment[eligible])
                point = eligible[np.lexsort((site_ids[eligible], -score))[0]]
            else:
                score = diag[eligible] if method == "coverage_point_variance_route" else info
                shortlist = eligible[np.lexsort((site_ids[eligible], -score))[:3]]
                point = shortlist[np.lexsort((site_ids[shortlist], increment[shortlist]))[0]]
        point = int(point)
        seq.append(point)
        available[point] = False
        covered |= covers[point]
        column = cond[:, point].copy()
        den = diag[point]+.25
        cross -= np.outer(cross[:, point].copy(), column)/den
        cond -= np.outer(column, column)/den
        diag = np.maximum(np.diag(cond), 0).copy()
    assert len(set(seq)) == 30
    return seq


def run():
    hashes = json.loads((OUT / "freeze_hashes.json").read_text())
    assert sha(OUT / "protocol.json") == hashes["protocol_sha256"]
    amendment = json.loads((OUT / "protocol_amendment_01.json").read_text(encoding="utf-8"))
    assert amendment["comparison_results_seen"] is False
    for name in ("Methods.csv", "QualityControlLevels.csv", "science_metadata.xml",
                 "Sites_all.csv", "Synoptic_DataValues.csv", "Variables.csv"):
        assert sha(RAW / name) == hashes["raw_sha256"][name], name
    sites, wide, mean, scale, signature = prepare()
    chain = sites.chainage_m.to_numpy()
    spatial = np.exp(-.5*((chain[:, None]-chain[None, :])/500)**2)
    env = np.exp(-np.sum((signature[:, None, :]-signature[None, :, :])**2, axis=2)/8)
    grid = np.arange(chain.min(), chain.max()+.01, 25)
    covers = abs(chain[:, None]-grid) <= 100
    rows, sequence_rows, prediction_rows = [], [], []
    for kernel_name, cov in [("historical_signature", .5*spatial+.5*env),
                             ("spatial_only", spatial)]:
        for date_index, date in enumerate(DATES[2:]):
            actual = wide.loc[date].reindex(sites.SiteCode).to_numpy()
            valid = np.isfinite(actual).all(1)
            residual = (actual-mean)/scale
            for fold in range(5):
                candidate = np.flatnonzero(valid & sites.fold.ne(fold).to_numpy())
                target = np.flatnonzero(valid & sites.fold.eq(fold).to_numpy())
                assert len(candidate) >= 30 and len(target) > 0
                for method_index, method in enumerate(METHODS):
                    for rep in range(32 if method == "random" else 1):
                        seq_local = choose(method, cov, candidate, target, chain[candidate],
                                           covers[candidate], sites.SiteCode.to_numpy()[candidate],
                                           2026102201+10000*date_index+100*fold+rep)
                        seq = candidate[seq_local]
                        sequence_rows.append(dict(kernel=kernel_name, date=date, fold=fold,
                            method=method, repetition=rep,
                            site_codes=json.dumps(sites.SiteCode.iloc[seq].tolist()),
                            site_indices=json.dumps(seq.tolist())))
                        for n in [10, 20, 30]:
                            chosen = seq[:n]
                            gram = cov[np.ix_(chosen, chosen)]+.25*np.eye(n)
                            alpha = np.linalg.solve(gram, residual[chosen])
                            pred_z = cov[np.ix_(target, chosen)] @ alpha
                            prediction = mean[target]+scale*pred_z
                            error = pred_z-residual[target]
                            support = covers[chosen].any(0).mean()
                            route = 2*chain[chosen].max()/1000
                            for j, variable in enumerate(VARIABLES):
                                rows.append(dict(kernel=kernel_name, date=date, fold=fold,
                                    method=method, repetition=rep, n_sampled=n, variable=variable,
                                    evaluated_n=len(target), candidate_n=len(candidate),
                                    squared_error_sum=float(np.sum(error[:, j]**2)),
                                    absolute_error_sum=float(np.sum(abs(error[:, j]))),
                                    mse_mgL2=float(np.mean((prediction[:, j]-actual[target, j])**2)),
                                    support_fraction=float(support), route_proxy_km=float(route)))
                            for k, target_id in enumerate(target):
                                prediction_rows.append(dict(kernel=kernel_name, date=date, fold=fold,
                                    method=method, repetition=rep, n_sampled=n,
                                    SiteCode=sites.SiteCode.iloc[target_id],
                                    **{f"observed_{v}": float(actual[target_id, j]) for j, v in enumerate(VARIABLES)},
                                    **{f"predicted_{v}": float(prediction[k, j]) for j, v in enumerate(VARIABLES)}))
            print(f"{kernel_name}: {date} completed.", flush=True)
    table = pd.DataFrame(rows)
    save("results_by_fold.csv", table)
    save("sequences.csv", sequence_rows)
    save("heldout_predictions.csv", prediction_rows)
    keys = ["kernel", "date", "method", "repetition", "n_sampled", "variable"]
    totals = table.groupby(keys, as_index=False)[["squared_error_sum", "absolute_error_sum", "evaluated_n"]].sum()
    totals["standardized_mse"] = totals.squared_error_sum/totals.evaluated_n
    totals["standardized_mae"] = totals.absolute_error_sum/totals.evaluated_n
    totals = totals.groupby([k for k in keys if k != "repetition"], as_index=False).mean(numeric_only=True)
    save("results_by_campaign_ion.csv", totals)
    overall = totals.groupby(["kernel", "method", "n_sampled"], as_index=False)[["standardized_mse", "standardized_mae"]].mean()
    comparisons = []
    for (kernel_name, n), group in overall.groupby(["kernel", "n_sampled"]):
        g = group.set_index("method")
        for method in g.index:
            if method == PRIMARY:
                continue
            comparisons.append(dict(kernel=kernel_name, n_sampled=n, comparator=method,
                mse_reduction_pct=float(100*(1-g.loc[PRIMARY, "standardized_mse"]/g.loc[method, "standardized_mse"]))))
    save("overall_metrics.csv", overall)
    save("overall_comparisons.csv", comparisons)
    support = table.drop_duplicates(["kernel", "date", "fold", "method", "repetition", "n_sampled"])
    base = support.loc[support.method.eq(BASE), ["kernel", "date", "fold", "n_sampled", "support_fraction"]]
    support = support.merge(base.rename(columns={"support_fraction": "baseline_support"}),
                            on=["kernel", "date", "fold", "n_sampled"], validate="many_to_one")
    support["support_ratio"] = support.support_fraction/support.baseline_support
    support["support_feasible"] = support.support_ratio >= .9-1e-12
    save("support_comparisons.csv", support)
    dump("run_summary.json", {
        "protocol_sha256": sha(OUT / "protocol.json"),
        "protocol_amendment_sha256": sha(OUT / "protocol_amendment_01.json"),
        "history_sites": len(sites), "heldout_campaigns": DATES[2:],
        "records_by_campaign": totals.groupby("date").evaluated_n.first().to_dict(),
        "comparisons": comparisons,
        "validation_checks": {
            "raw_hashes_match": True,
            "no_duplicate_measurements": True,
            "candidate_target_disjoint": True,
            "all_methods_and_budgets_retained": True,
        },
    })
    print(overall.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    freeze() if args.freeze else run()
