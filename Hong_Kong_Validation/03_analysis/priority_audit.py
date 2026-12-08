"""Budget-matched monthly priority-list replay, with training-only priors and residuals."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from design import (RESULTS, Geography, RANDOM_REPEATS, Tour, load_data, paired_summary,
                    random_seed, save, train_boundary)

POLICIES = ("history", "boundary_route", "boundary_only", "coverage_route", "maximin", "random")
BUDGETS = (10, 20, 30)
OUT = RESULTS / "priority"


def rank(scores, ids):
    return np.lexsort((ids, -scores))


def tie_weights(scores, k):
    cutoff = np.sort(scores)[-k]
    above, tied = scores > cutoff, scores == cutoff
    weights = above.astype(float)
    weights[tied] = (k - above.sum()) / tied.sum()
    return weights


def boundary_choice(available, current, prior, residuals, ids, k, tour, policy):
    current_order = rank(current, ids)
    inside = np.zeros(len(ids), dtype=bool)
    inside[current_order[:k]] = True
    threshold = current[current_order[k - 1:k + 1]].mean()
    offsets = threshold - prior[available]
    fraction_below = np.searchsorted(residuals, offsets, side="left") / len(residuals)
    prob = np.where(inside[available], fraction_below, 1 - fraction_below)
    ranked = available[np.lexsort((ids[available], np.abs(offsets), -prob))]
    if policy == "boundary_only":
        return int(ranked[0])
    if (len(tour.selected) + 1) % 5 == 0:
        return tour.explore(available)
    return tour.cheapest(ranked[:3])


def replay(geo, prior, residuals, k, policy, permutation, reveal, budgets):
    """Selector sees station metadata, a fixed prior, and only outcomes already requested."""
    tour = Tour(geo)
    current = prior.copy()
    eligible = np.ones(len(prior), dtype=bool)
    history, snapshots = [], {}
    if policy == "history":
        return {b: (current.copy(), [], 0., 0) for b in budgets}, history
    for step in range(1, max(budgets) + 1):
        available = np.flatnonzero(eligible)
        if policy in ("boundary_route", "boundary_only"):
            chosen = boundary_choice(available, current, prior, residuals, geo.ids, k, tour, policy)
        elif policy == "coverage_route":
            chosen = tour.cheapest(tour.coverage_candidates(available))
        elif policy == "maximin":
            chosen = tour.explore(available)
        elif policy == "random":
            chosen = int(permutation[step - 1])
        else:
            raise ValueError(policy)
        assert eligible[chosen]
        current[chosen] = reveal(chosen)
        incremental_km = tour.add(chosen)
        eligible[chosen] = False
        history.append((step, geo.ids[chosen], current[chosen], incremental_km))
        if step in budgets:
            snapshots[step] = (current.copy(), tour.selected.copy(), tour.length(), len(tour.rivers))
    return snapshots, history


def one_window(group, prior_table, pools, scenario, window):
    month = int(group.month.iloc[0])
    q = (month - 1) // 3 + 1
    group = group.sort_values("station").reset_index(drop=True)
    geo = Geography(group[["station", "latitude", "longitude", "river"]])
    ids = geo.ids
    prior = prior_table.loc[ids, q].to_numpy()
    observed = group.z.to_numpy()
    assert np.isfinite(prior).all() and np.isfinite(observed).all()
    n = len(ids)
    k = math.ceil(n / 5)
    budgets = {math.ceil(n * pct / 100): pct for pct in BUDGETS}
    gold = rank(observed, ids)[:k]
    gold_set = set(gold)
    first = set(rank(prior, ids)[:k])
    gold_weights = tie_weights(observed, k)
    cutoff = observed[gold[-1]]
    base = dict(scenario=scenario, window=window, month=month, n=n, k=k, eligible_rivers=group.river.nunique())
    rows, traces, rankings = [], [], []
    for policy in POLICIES:
        reps = range(RANDOM_REPEATS) if policy == "random" else [0]
        for rep in reps:
            permutation = None
            if policy == "random":
                rng = np.random.default_rng(random_seed("priority", month, window, rep))
                permutation = rng.permutation(n)
            snapshots, trace = replay(geo, prior, pools[q], k, policy, permutation,
                                       observed.__getitem__, budgets)
            keys = dict(**base, policy=policy, replicate=rep)
            if scenario == "primary":
                traces.extend(dict(month=month, policy=policy, replicate=rep, step=s,
                                   station=station, revealed_log1p_n=val, insertion_km=cost)
                              for s, station, val, cost in trace)
            for budget, pct in budgets.items():
                scores, selected, route_km, n_rivers = snapshots[budget]
                chosen = rank(scores, ids)[:k]
                chosen_set = set(chosen)
                recovered = len(chosen_set & gold_set)
                hit = len(set(selected) & gold_set)
                rec = dict(**keys, budget_pct=pct, design_budget=budget, audited=len(selected), recovered=recovered,
                           recall=recovered/k, tie_recall=tie_weights(scores, k) @ gold_weights / k,
                           added_to_list=len(chosen_set - first), newly_recovered=len((chosen_set - first) & gold_set),
                           newly_lost=len((first - chosen_set) & gold_set), directly_audited_high=hit,
                           route_km=route_km, rivers_audited=n_rivers,
                           observed_cutoff_mgN_L=np.expm1(cutoff), observed_tied_at_cutoff=int((observed == cutoff).sum()),
                           observed_slots_at_cutoff=int(k - (observed > cutoff).sum()))
                rows.append(rec)
                if scenario == "primary" and policy != "random":
                    rankings.append(dict(month=month, budget_pct=pct, policy=policy,
                                         reference_top="|".join(ids[gold]), predicted_top="|".join(ids[chosen]),
                                         audited_in_order="|".join(ids[selected])))
    return rows, traces, rankings


def main():
    detail, trace, ranks, windows = [], [], [], []
    specifications = [("primary", "half", True), ("dl_zero", "lower", True), ("dl_full", "upper", True),
                      ("annual_prior", "half", False), ("half_month", "half", True)]
    for scenario, substitution, seasonal in specifications:
        train, test = load_data(substitution)
        ids = np.sort(train.station.unique())
        priors, pools, errors = train_boundary(train, ids, seasonal)
        if scenario == "primary":
            save(priors.rename_axis("station").reset_index().rename(columns={q:f"Q{q}_log1p" for q in range(1,5)}),
                 OUT, "training_station_quarter_priors.csv")
            save(errors, OUT, "training_leave_year_out_errors.csv")
        for month, group in test.groupby("month"):
            if scenario == "half_month":
                assert group.n_dates.eq(1).all(), "Use station-day records to recompute multi-date split windows"
                subsets = [("days_01_15", group[group.first_date.dt.day <= 15]),
                           ("days_16_end", group[group.first_date.dt.day > 15])]
            else:
                subsets = [("full", group)]
            for window, subset in subsets:
                if scenario in ("primary", "half_month"):
                    windows.append(dict(month=month, window=window, n=len(subset), n_dates=subset.first_date.nunique(),
                                        first_date=subset.first_date.min(), last_date=subset.last_date.max(),
                                        used=len(subset) >= 10, river_count=subset.river.nunique()))
                if len(subset) < 10:
                    continue
                rows, steps, lists = one_window(subset, priors, pools, scenario, window)
                detail.extend(rows)
                trace.extend(steps)
                ranks.extend(lists)
        print(f"Completed {scenario}", flush=True)
    df = pd.DataFrame(detail)
    dims = ["scenario", "window", "month", "n", "k", "eligible_rivers", "policy", "budget_pct", "design_budget"]
    vals = ["audited", "recovered", "recall", "tie_recall", "added_to_list", "newly_recovered",
            "newly_lost", "directly_audited_high", "route_km", "rivers_audited",
            "observed_cutoff_mgN_L", "observed_tied_at_cutoff", "observed_slots_at_cutoff"]
    monthly = df.groupby(dims, as_index=False)[vals].mean()
    save(monthly, OUT, "monthly_metrics.csv")
    save(df[df.scenario.eq("primary")], OUT, "primary_replicates.csv")
    save(pd.DataFrame(trace), OUT, "primary_selections.csv")
    save(pd.DataFrame(ranks), OUT, "primary_lists.csv")
    save(pd.DataFrame(windows), OUT, "sampling_windows.csv")
    summary = monthly.groupby(["scenario", "window", "budget_pct", "policy"], as_index=False).agg(
        months=("month", "size"), mean_recall=("recall", "mean"), tie_recall=("tie_recall", "mean"),
        mean_hits=("recovered", "mean"), mean_direct_high=("directly_audited_high", "mean"),
        mean_route_km=("route_km", "mean"), mean_rivers=("rivers_audited", "mean"),
        mean_newly_recovered=("newly_recovered", "mean"), mean_newly_lost=("newly_lost", "mean"))
    save(summary, OUT, "summary.csv")
    pairs = []
    for (scenario, window, pct), part in monthly.groupby(["scenario", "window", "budget_pct"]):
        measures = part.pivot(index="month", columns="policy", values="recall")
        for baseline in POLICIES:
            if baseline == "boundary_route":
                continue
            delta = (measures.boundary_route - measures[baseline]) * 100
            differences = (paired_summary(delta) if len(delta) == 12 else
                           dict(mean_delta=delta.mean(), block_low=np.nan, block_high=np.nan,
                                wins=int((delta > 1e-9).sum()), ties=int((delta.abs() <= 1e-9).sum()),
                                losses=int((delta < -1e-9).sum())))
            pairs.append(dict(scenario=scenario, window=window, budget_pct=pct, comparator=baseline,
                              units="percentage points", months=len(delta), **differences))
    save(pd.DataFrame(pairs), OUT, "paired_comparisons.csv")
    print(summary.query("scenario=='primary' and budget_pct==20").to_string(index=False))


if __name__ == "__main__":
    main()
