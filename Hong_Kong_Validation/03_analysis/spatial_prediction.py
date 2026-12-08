"""Predict 2025 nitrate at stations kept out of every audit in their evaluation fold."""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd

from design import (RESULTS, Geography, RANDOM_REPEATS, Tour, attach_prior, fitted_priors,
                    load_data, paired_summary, random_seed, save)

OUT = RESULTS / "prediction"
POLICIES = ("history", "information_coverage_route", "coverage_route", "maximin", "random")


def station_folds(ids):
    order = sorted(ids, key=lambda s: (hashlib.sha256(s.encode("utf-8")).digest(), s))
    return pd.Series({s: i % 5 + 1 for i, s in enumerate(order)}, name="target_fold").reindex(ids)


def train_covariance(training, priors, ids):
    assert training.year.max() == 2024
    training = training.copy()
    training["residual"] = training.z - attach_prior(training, priors)
    matrix = training.pivot(index=["year", "month"], columns="station", values="residual").reindex(columns=ids)
    centered = matrix.subtract(matrix.mean(axis=0)).fillna(0).to_numpy()
    empirical = centered.T @ centered / (len(centered) - 1)
    cov = .5 * empirical + .5 * np.diag(np.diag(empirical))
    cov += np.eye(len(ids)) * 1e-8
    assert np.linalg.eigvalsh(cov).min() > 0
    return cov


def select(geo, pool, targets, cov, policy, rep, fold, budget):
    """Static design: the selection routine has no 2025 outcome argument."""
    tour = Tour(geo)
    candidate = np.ones(len(pool), dtype=bool)
    conditional = cov.copy() if policy == "information_coverage_route" else None
    permutation = np.random.default_rng(random_seed("prediction", fold, rep)).permutation(len(pool))
    for step in range(budget if policy != "history" else 0):
        available = np.flatnonzero(candidate)
        if policy == "maximin":
            idx = tour.explore(available)
        elif policy == "random":
            idx = int(permutation[step])
        else:
            eligible = tour.coverage_candidates(available)
            if policy == "information_coverage_route":
                global_eligible = pool[eligible]
                cross = conditional[np.ix_(targets, global_eligible)]
                reduction = np.mean(np.square(cross), axis=0) / conditional.diagonal()[global_eligible]
                ranked = np.lexsort((geo.ids[eligible], -reduction))
                eligible = eligible[ranked[:3]]
            idx = tour.cheapest(eligible)
        tour.add(idx)
        candidate[idx] = False
        if conditional is not None:
            station = pool[idx]
            column = conditional[:, station].copy()
            conditional -= np.outer(column, column) / column[station]
    selected = pool[tour.selected]
    assert not np.intersect1d(selected, targets).size
    return selected, tour.length(), len(tour.rivers)


def conditional_predict(selected, targets, cov, target_prior, audited_values, audited_prior):
    if not len(selected):
        return target_prior.copy()
    coefs = np.linalg.solve(cov[np.ix_(selected, selected)], cov[np.ix_(selected, targets)])
    return target_prior + (audited_values - audited_prior) @ coefs


def main():
    train, test = load_data()
    ids = np.sort(train.station.unique())
    priors = fitted_priors(train, ids)
    cov = train_covariance(train, priors, ids)
    fold_ids = station_folds(ids)
    save(fold_ids.rename_axis("station").reset_index(), OUT, "heldout_folds.csv")
    meta = test.loc[:, ["station", "river", "zone", "latitude", "longitude"]].drop_duplicates().set_index("station")
    meta = meta.loc[ids].reset_index()
    all_obs = test.pivot(index="month", columns="station", values="z").loc[range(1, 13), ids].to_numpy()
    assert np.isfinite(all_obs).all()
    prior = np.stack([priors[(m - 1) // 3 + 1].to_numpy() for m in range(1, 13)])
    site_rows, design_rows = [], []
    for fold in range(1, 6):
        targets = np.flatnonzero(fold_ids.to_numpy() == fold)
        pool = np.flatnonzero(fold_ids.to_numpy() != fold)
        geo = Geography(meta.iloc[pool].reset_index(drop=True))
        budget = math.ceil(len(pool) / 5)
        for policy in POLICIES:
            reps = RANDOM_REPEATS if policy == "random" else 1
            pred_total = np.zeros((12, len(targets)))
            loss_total = np.zeros_like(pred_total)
            abs_total = np.zeros_like(pred_total)
            for rep in range(reps):
                chosen, km, nr = select(geo, pool, targets, cov, policy, rep, fold, budget)
                pred = conditional_predict(chosen, targets, cov, prior[:, targets],
                                           all_obs[:, chosen], prior[:, chosen])
                pred_total += pred
                # The quarantined observations are used for evaluation only.
                delta = all_obs[:, targets] - pred
                loss_total += delta ** 2
                abs_total += np.abs(delta)
                design_rows.append(dict(fold=fold, policy=policy, replicate=rep, candidates=len(pool),
                                        n_targets=len(targets), budget=budget, audited=len(chosen),
                                        route_km=km, rivers_audited=nr, selected="|".join(ids[chosen])))
            for month in range(1, 13):
                for j, index in enumerate(targets):
                    site_rows.append(dict(month=month, station=ids[index], fold=fold, policy=policy, replicates=reps,
                                          observed_log1p=all_obs[month-1, index], prior_log1p=prior[month-1, index],
                                          mean_predicted_log1p=pred_total[month-1, j]/reps,
                                          mean_sq_error=loss_total[month-1, j]/reps,
                                          mean_abs_error=abs_total[month-1, j]/reps))
    site = pd.DataFrame(site_rows)
    design = pd.DataFrame(design_rows)
    month = site.groupby(["policy", "month"], as_index=False).agg(n_targets=("station", "size"),
        mse=("mean_sq_error", "mean"), mae_log=("mean_abs_error", "mean"))
    month["rmse_log"] = np.sqrt(month.mse)
    assert month.n_targets.eq(len(ids)).all()
    mean_design = design.groupby(["fold", "policy"], as_index=False)[["route_km", "rivers_audited"]].mean()
    summary = month.groupby("policy", as_index=False)[["rmse_log", "mae_log"]].mean().merge(
        mean_design.groupby("policy", as_index=False)[["route_km", "rivers_audited"]].mean(), on="policy")
    table = month.pivot(index="month", columns="policy", values="rmse_log")
    paired = [dict(comparator=p, **paired_summary(table[p] - table.information_coverage_route))
              for p in POLICIES if p != "information_coverage_route"]
    for table, name in [(design, "fold_designs"), (site, "heldout_predictions"), (month, "monthly_errors"),
                        (summary, "summary"), (pd.DataFrame(paired), "paired_reductions")]:
        save(table, OUT, name + ".csv")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
