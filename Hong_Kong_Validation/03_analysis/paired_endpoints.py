"""Post hoc Hong Kong audit replay with two endpoints and one observation budget.

Run with --hk-root pointing to the unpacked Hong_Kong_Validation directory.
Each policy spends its own 13 visits once, not 13 visits for each endpoint.
This is a comparison at fixed sample count, not fixed total expenditure.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def run(root, out):
    sys.path.insert(0, str(root / "03_analysis"))
    from design import Geography, load_data, paired_summary, save, train_boundary
    from priority_audit import rank, replay, tie_weights
    from spatial_prediction import conditional_predict, select, station_folds, train_covariance

    train, test = load_data()
    ids = np.sort(train.station.unique())
    assert len(ids) == 81 and len(train) == 1944 and len(test) == 972
    assert set(train.year) == {2023, 2024} and set(test.year) == {2025}
    priors, err, _ = train_boundary(train, ids)
    cov = train_covariance(train, priors, ids)
    folds = station_folds(ids).to_numpy()
    existing = pd.read_csv(root / "06_results/prediction/heldout_folds.csv").set_index("station")
    np.testing.assert_array_equal(folds, existing.loc[ids, "target_fold"])
    meta = train[["station", "river", "latitude", "longitude"]].drop_duplicates().set_index("station")
    assert meta.index.is_unique
    measured = test.pivot(index="month", columns="station", values="z").loc[range(1, 13), ids]
    policies = ("history", "coverage_route", "information_coverage_route", "boundary_route", "boundary_only")
    outcomes, predictions = [], []
    for fold in range(1, 6):
        pool = np.flatnonzero(folds != fold)
        target = np.flatnonzero(folds == fold)
        pool_ids = ids[pool]
        geo = Geography(meta.loc[pool_ids].reset_index())
        k = math.ceil(len(pool) / 5)
        assert k == 13 and 16 <= len(target) <= 17
        for month in range(1, 13):
            quarter = (month - 1) // 3 + 1
            prior = priors[quarter].to_numpy()
            obs = measured.loc[month].to_numpy()
            for policy in policies:
                current = prior[pool].copy()
                if policy.startswith("boundary"):
                    revealed = []

                    def reveal(i):
                        assert 0 <= i < len(pool) and i not in revealed
                        revealed.append(i)
                        return obs[pool[i]]

                    snap, _ = replay(geo, prior[pool], err[quarter], k, policy, None, reveal, [k])
                    current, selected, km, rivers = snap[k]
                    assert selected == revealed
                    chosen = pool[selected]
                else:
                    chosen, km, rivers = select(geo, pool, target, cov, policy, 0, fold, k)
                    current[np.searchsorted(pool, chosen)] = obs[chosen]
                assert len(set(chosen)) == (0 if policy == "history" else k)
                assert not set(chosen).intersection(target)
                chosen_top = rank(current, pool_ids)[:k]
                pred = conditional_predict(chosen, target, cov, prior[target], obs[chosen], prior[chosen])
                # Reference rankings and target concentrations enter only after the policy has stopped.
                reference = rank(obs[pool], pool_ids)[:k]
                n_hit = len(set(chosen_top).intersection(reference))
                outcomes.append(dict(month=month, fold=fold, policy=policy, eligible=len(pool),
                    heldout=len(target), audits=len(chosen), k=k, recovered=n_hit, recall=n_hit/k,
                    tie_recall=tie_weights(current, k) @ tie_weights(obs[pool], k)/k, route_km=km,
                    rivers=rivers, audited_order="|".join(ids[chosen]), predicted_list="|".join(pool_ids[chosen_top]),
                    reference_list="|".join(pool_ids[reference])))
                predictions.extend(dict(month=month, fold=fold, policy=policy, station=s, observed_log1p=y,
                                        predicted_log1p=mu, sq_error=(y-mu)**2)
                                   for s, y, mu in zip(ids[target], obs[target], pred))
    design = pd.DataFrame(outcomes)
    pred = pd.DataFrame(predictions)
    assert len(design) == 300 and len(pred) == 4860
    assert not pred.duplicated(["policy", "month", "station"]).any()
    monthly = design.groupby(["policy", "month"], as_index=False)[
        ["audits", "recovered", "recall", "tie_recall", "route_km", "rivers"]].mean()
    loss = pred.groupby(["policy", "month"]).sq_error.mean().pow(.5).rename("rmse_log")
    monthly = monthly.merge(loss, on=["policy", "month"], validate="1:1")
    # Independent anchor: reproduce all 36 month/policy RMSEs of the archived prediction design.
    archive = pd.read_csv(root / "06_results/prediction/monthly_errors.csv")
    match = monthly.merge(archive, on=["month", "policy"], suffixes=("", "_archive"))
    assert len(match) == 36
    np.testing.assert_allclose(match.rmse_log, match.rmse_log_archive, atol=2e-11, rtol=0)
    summary = monthly.groupby("policy", as_index=False).mean(numeric_only=True).drop(columns="month")
    paired = []
    for policy, comp in [("boundary_route", "information_coverage_route"), ("boundary_route", "coverage_route"),
                         ("boundary_only", "information_coverage_route"),
                         ("information_coverage_route", "coverage_route")]:
        a, b = (monthly[monthly.policy.eq(p)].set_index("month").sort_index() for p in (policy, comp))
        for metric, mult in [("recall", 100), ("tie_recall", 100), ("rmse_log", 1), ("route_km", 1)]:
            paired.append(dict(policy=policy, comparator=comp, metric=metric, **paired_summary((a[metric]-b[metric])*mult)))
    for name, df in [("fold_audits", design), ("heldout_predictions", pred), ("monthly", monthly),
                     ("summary", summary), ("paired_monthly_contrasts", pd.DataFrame(paired))]:
        save(df, out, name + ".csv")
    source = root / "02_data/station_months.csv"
    print("Input SHA-256:", hashlib.sha256(source.read_bytes()).hexdigest())
    print(summary.to_string(index=False))
    print(pd.DataFrame(paired).iloc[:8].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hk-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.hk_root.resolve(strict=True), args.out.resolve())
