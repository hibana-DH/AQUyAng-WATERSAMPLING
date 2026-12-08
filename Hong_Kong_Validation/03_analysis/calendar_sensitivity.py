"""Post-primary sensitivity: known visit schedule and no within-day chemistry feedback."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from design import (RESULTS, Geography, RANDOM_REPEATS, Tour, load_data, paired_summary, random_seed,
                    save, train_boundary)
from priority_audit import POLICIES, boundary_choice, rank, tie_weights

OUT = RESULTS / "calendar"


def daily_schedule(group, budget):
    # Integer arithmetic prevents numerical ambiguity in the largest remainders.
    days = group.groupby("first_date").indices
    counts = np.array([len(v) for v in days.values()])
    n = counts.sum()
    quota = budget * counts // n
    rem = budget * counts % n
    order = np.lexsort((np.arange(len(counts)), -rem))
    quota[order[:budget-quota.sum()]] += 1
    assert quota.sum() == budget and np.all(quota <= counts)
    return [(date, idx, int(b)) for (date,idx),b in zip(days.items(),quota)]


def replay_calendar(geo, prior, errors, k, policy, rep, month, calendar, reveal):
    scores = prior.copy()
    tour = Tour(geo)
    trace = []
    if policy == "history":
        return scores, tour, trace
    rng = np.random.default_rng(random_seed("calendar",month,rep))
    for day, candidates, quota in calendar:
        available = np.sort(candidates)
        batch = []
        for _ in range(quota):
            if policy in ("boundary_route","boundary_only"):
                i = boundary_choice(available,scores,prior,errors,geo.ids,k,tour,policy)
            elif policy == "coverage_route":
                i = tour.cheapest(tour.coverage_candidates(available))
            elif policy == "maximin":
                i = tour.explore(available)
            else:
                i = int(rng.choice(available))
            tour.add(i)
            trace.append(dict(month=month,policy=policy,replicate=rep,date=day,
                              step=len(tour.selected),station=geo.ids[i]))
            batch.append(i)
            available = available[available != i]
        # Every choice for this day has been finalized before the first result is read.
        for i in batch:
            scores[i] = reveal(i)
    return scores,tour,trace


def main():
    train,test = load_data()
    priors,pools,_ = train_boundary(train,np.sort(train.station.unique()))
    details, traces, quotas = [], [], []
    for month,g in test.groupby("month"):
        g = g.sort_values("station").reset_index(drop=True)
        assert g.n_dates.eq(1).all()
        geo = Geography(g[["station","latitude","longitude","river"]])
        q = (month-1)//3+1
        prior = priors.loc[geo.ids,q].to_numpy()
        n = len(g)
        budget = k = math.ceil(n/5)
        calendar = daily_schedule(g,budget)
        obs = g.z.to_numpy()
        gold = set(rank(obs,geo.ids)[:k])
        weights = tie_weights(obs,k)
        for day,idx,b in calendar:
            quotas.append(dict(month=month,date=day,candidates=len(idx),quota=b))
        for policy in POLICIES:
            for rep in range(RANDOM_REPEATS if policy=="random" else 1):
                scores,tour,steps = replay_calendar(geo,prior,pools[q],k,policy,rep,month,calendar,obs.__getitem__)
                predicted = set(rank(scores,geo.ids)[:k])
                found = len(gold & predicted)
                details.append(dict(month=month,policy=policy,replicate=rep,k=k,audited=len(tour.selected),
                                    recovered=found,recall=found/k,tie_recall=tie_weights(scores,k)@weights/k,
                                    route_km=tour.length(),rivers_audited=len(tour.rivers)))
                traces.extend(steps)
    detail = pd.DataFrame(details)
    monthly = detail.groupby(["month","policy"],as_index=False)[
        ["k","audited","recovered","recall","tie_recall","route_km","rivers_audited"]].mean()
    comparisons = monthly.pivot(index="month",columns="policy",values="recall")
    paired = [dict(comparator=p,**paired_summary(100*(comparisons.boundary_route-comparisons[p])))
              for p in POLICIES if p!="boundary_route"]
    for frame,name in [(pd.DataFrame(quotas),"daily_quotas"),(pd.DataFrame(traces),"selections"),
                       (detail,"replicate_metrics"),(monthly,"monthly_metrics"),(pd.DataFrame(paired),"paired_comparisons")]:
        save(frame,OUT,name+".csv")
    print(monthly.groupby("policy").recall.mean().to_string())
    print(pd.DataFrame(paired).to_string(index=False))


if __name__ == "__main__":
    main()
