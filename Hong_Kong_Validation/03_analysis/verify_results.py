"""Independent reconstruction of ranks, audit histories, route costs and held-out predictions."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, DATA, RESULTS = ROOT / "01_raw", ROOT / "02_data", ROOT / "06_results"


def official_rows():
    records = defaultdict(dict)
    sets = []
    for y in (2023, 2024, 2025):
        stations = set()
        with (RAW / f"chemistry_{y}.csv").open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                s = row["Station"]
                d = date.fromisoformat(row["Dates"])
                value = row["Nitrate-Nitrogen (mg/L)"]
                n = float(value.lstrip("<")) * (0.5 if value.startswith("<") else 1.0)
                assert d.year == y and s not in records[y, d.month]
                records[y, d.month][s] = n
                stations.add(s)
        sets.append(stations)
    return records, sorted(set.intersection(*sets))


def chronological_priors(raw, ids, years):
    return {(q, s): median([math.log1p(raw[y, m][s]) for y in years for m in range(3*q-2,3*q+1)])
            for q in range(1, 5) for s in ids}


def distance_matrix(coords):
    lat, lon = np.deg2rad(coords).T
    dl, do = lat[:, None] - lat, lon[:, None] - lon
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.sin(dl / 2)**2 +
                                     np.outer(np.cos(lat), np.cos(lat)) * np.sin(do / 2)**2))


def check_route(sequence, idx, coords, increments=None):
    d = coords
    dep = len(d)-1
    ordered = [dep, dep]
    for step, s in enumerate(sequence):
        i = idx[s]
        left, right = np.array(ordered[:-1]), np.array(ordered[1:])
        changes = np.maximum(d[left,i] + d[i,right] - d[left,right], 0)
        at = int(np.argmin(np.round(changes, 10)))
        if increments is not None:
            assert abs(changes[at] - increments[step]) < 5e-8
        ordered.insert(at+1, i)
    return sum(d[a,b] for a,b in zip(ordered, ordered[1:]))


def check_primary(raw, ids, priors):
    base = RESULTS / "priority"
    errors = pd.read_csv(base / "training_leave_year_out_errors.csv")
    assert len(errors) == 1944 and set(errors.year) == {2023, 2024}
    for year, g in errors.groupby("year"):
        other_year = 2024 if year == 2023 else 2023
        other = chronological_priors(raw, ids, [other_year])
        for row in g.itertuples():
            expected = math.log1p(raw[year, row.month][row.station]) - other[row.quarter, row.station]
            assert abs(row.error - expected) < 1e-10
    static = pd.read_csv(base / "training_station_quarter_priors.csv").set_index("station")
    for (q,s), p in priors.items():
        assert abs(static.loc[s,f"Q{q}_log1p"] - p) < 1e-10
    # np.log1p matches the analysis transform exactly at machine-precision ties.
    score_cache = {}
    for q in range(1,5):
        score_cache[q] = {s:np.median([np.log1p(raw[y,j][s]) for y in (2023,2024)
                                        for j in range(3*q-2,3*q+1)]) for s in ids}
    steps = pd.read_csv(base / "primary_selections.csv")
    groups = {key:g.sort_values("step") for key,g in steps.groupby(["month","policy","replicate"])}
    ranks = pd.read_csv(base / "primary_lists.csv", keep_default_na=False).set_index(["month","budget_pct","policy"])
    metrics = pd.read_csv(base / "primary_replicates.csv")
    monthly = pd.read_csv(base / "monthly_metrics.csv")
    meta = pd.read_csv(DATA / "station_crosswalk.csv")
    meta = meta[meta.year.eq(2025) & meta.common_station].set_index("station").loc[ids]
    coords = meta[["latitude","longitude"]].to_numpy()
    d = distance_matrix(np.vstack([coords, np.median(coords,axis=0)]))
    idx = {s:i for i,s in enumerate(ids)}
    n = len(ids)
    k = math.ceil(n*.2)
    for row in metrics.itertuples():
        month, policy = row.month, row.policy
        b = math.ceil(n*row.budget_pct/100)
        truth = raw[2025,month]
        reference = sorted(ids, key=lambda s:(-truth[s],s))[:k]
        audit = []
        if policy != "history":
            trace = groups[month,policy,row.replicate].iloc[:b]
            audit = trace.station.tolist()
            assert list(trace.step) == list(range(1,b+1)) and len(set(audit)) == b
            assert all(abs(r.revealed_log1p_n-math.log1p(truth[r.station])) < 1e-10 for r in trace.itertuples())
            km = check_route(audit, idx, d, trace.insertion_km.to_numpy())
            assert abs(km-row.route_km) < 1e-7
        assert row.n == n and row.k == k and row.design_budget == b and row.audited == len(audit)
        assert row.rivers_audited == meta.loc[audit, "river"].nunique()
        scores = score_cache[(month-1)//3+1].copy()
        scores.update({s:np.log1p(truth[s]) for s in audit})
        chosen = sorted(ids, key=lambda s:(-scores[s],s))[:k]
        hits = len(set(reference).intersection(chosen))
        assert hits == row.recovered and abs(hits/k - row.recall) < 2e-11
        assert len(set(audit).intersection(reference)) == row.directly_audited_high
        if policy != "random":
            saved = ranks.loc[month,row.budget_pct,policy]
            assert saved.reference_top.split("|") == reference and saved.predicted_top.split("|") == chosen
            assert saved.audited_in_order == "|".join(audit)
    grouped = metrics.groupby(["month","policy","budget_pct"]).recall.mean().sort_index()
    saved = monthly.query('scenario=="primary"').set_index(["month","policy","budget_pct"]).recall.sort_index()
    assert np.allclose(grouped, saved, atol=1e-11, rtol=0)
    # Reproduce the prospective publication decision from saved comparisons.
    summary = pd.read_csv(base / "summary.csv")
    primary = summary.query('scenario=="primary" and budget_pct==20').set_index("policy")
    pairs = pd.read_csv(base / "paired_comparisons.csv").query('scenario=="primary"')
    pp = pairs.set_index(["budget_pct","comparator"])
    checks = dict(one_extra_station=primary.loc["boundary_route","mean_hits"] - primary.loc["history","mean_hits"] >= 1,
                  all_simple_controls=all(pp.loc[(20,p),"mean_delta"] > 0 for p in ("random","maximin","coverage_route")),
                  random_lower_interval=pp.loc[(20,"random"),"block_low"] > 0,
                  budget_direction=all(pp.loc[(b,"random"),"mean_delta"] > 0 for b in (10,30)),
                  monthly_consistency=pp.loc[(20,"random"),"wins"] >= 6,
                  tie_sensitivity=primary.loc["boundary_route","tie_recall"] > primary.loc[["history","random"],"tie_recall"].max())
    for scenario in ("dl_zero","dl_full"):
        part = summary.query("scenario==@scenario and budget_pct==20").set_index("policy").mean_recall
        checks[scenario] = part.boundary_route > max(part.history,part.random)
    return len(metrics), {k:bool(v) for k,v in checks.items()}


def check_prediction(raw, ids):
    base = RESULTS / "prediction"
    fold = pd.read_csv(base / "heldout_folds.csv").set_index("station").target_fold
    permutation = sorted(ids,key=lambda s:hashlib.sha256(s.encode()).digest())
    assert all(fold[s] == j%5 + 1 for j,s in enumerate(permutation))
    plan = pd.read_csv(base / "fold_designs.csv",keep_default_na=False)
    preds = pd.read_csv(base / "heldout_predictions.csv")
    assert not preds.duplicated(["month","station","policy"]).any()
    obs = np.array([[np.log1p(raw[2025,m][s]) for s in ids] for m in range(1,13)])
    training = np.array([[np.log1p(raw[y,m][s]) for s in ids] for y in (2023,2024) for m in range(1,13)])
    qmed = np.array([np.median(training[np.array([j%12//3 for j in range(24)])==q],axis=0) for q in range(4)])
    month_prior = np.repeat(qmed,3,axis=0)
    empirical = np.cov((training - np.tile(month_prior,(2,1))).T)
    cov = (empirical+np.diag(np.diag(empirical)))*.5 + np.eye(len(ids))*1e-8
    idx = {s:i for i,s in enumerate(ids)}
    for (f,p),plans in plan.groupby(["fold","policy"]):
        targets = [idx[s] for s in ids if fold[s] == f]
        errors = np.zeros((12,len(targets)))
        for row in plans.itertuples():
            sel = [idx[s] for s in row.selected.split("|") if s]
            assert len(set(sel)) == len(sel) == row.audited and not set(sel).intersection(targets)
            assert row.candidates == len(ids)-len(targets) and row.budget == math.ceil(row.candidates/5)
            assert row.audited == (0 if p == "history" else row.budget)
            predicted = month_prior[:,targets].copy()
            if sel:
                obs_weight = np.linalg.solve(cov[np.ix_(sel,sel)], (obs[:,sel] - month_prior[:,sel]).T)
                predicted += (cov[np.ix_(targets,sel)] @ obs_weight).T
            errors += (predicted-obs[:,targets])**2
        actual = preds.query("fold==@f and policy==@p").pivot(index="month",columns="station",values="mean_sq_error")
        assert np.allclose(errors/len(plans), actual[[ids[i] for i in targets]], atol=1e-10, rtol=0)
    return len(plan), len(preds)


def check_calendar(raw, ids):
    base = RESULTS / "calendar"
    with (RAW / "chemistry_2025.csv").open(encoding="utf-8-sig",newline="") as f:
        visits = {(date.fromisoformat(r["Dates"]).month, r["Station"]):r["Dates"] for r in csv.DictReader(f)}
    plan = pd.read_csv(base/"daily_quotas.csv").set_index(["month","date"])
    by_month = plan.groupby(level=0).quota.sum()
    assert by_month.eq(17).all() and len(by_month)==12
    trace = pd.read_csv(base/"selections.csv")
    groups = {k:g.sort_values("step") for k,g in trace.groupby(["month","policy","replicate"])}
    metrics = pd.read_csv(base/"replicate_metrics.csv")
    priors = {}
    for m in range(1,13):
        months = range(3*((m-1)//3)+1,3*((m-1)//3)+4)
        priors[m] = {s:np.median([np.log1p(raw[y,j][s]) for y in (2023,2024) for j in months]) for s in ids}
    for row in metrics.itertuples():
        m = row.month
        score = priors[m].copy()
        reference = set(sorted(ids,key=lambda s:(-raw[2025,m][s],s))[:17])
        if row.policy != "history":
            audit = groups[m,row.policy,row.replicate]
            assert audit.date.is_monotonic_increasing and audit.station.nunique()==17
            assert audit.groupby("date").size().to_dict() == plan.loc[m].query("quota>0").quota.to_dict()
            assert all(visits[m,r.station] == r.date for r in audit.itertuples())
            score.update({s:np.log1p(raw[2025,m][s]) for s in audit.station})
        listed = sorted(ids,key=lambda s:(-score[s],s))[:17]
        assert len(reference.intersection(listed)) == row.recovered
    return len(metrics)


def main():
    raw, ids = official_rows()
    priors = chronological_priors(raw, ids, (2023,2024))
    count, checks = check_primary(raw,ids,priors)
    spatial_designs, spatial_losses = check_prediction(raw,ids)
    scheduled = check_calendar(raw,ids)
    result = dict(status="pass", raw_station_days=sum(len(x) for x in raw.values()), common_stations=len(ids),
                  training_station_months=24*len(ids), test_station_months=12*len(ids),
                  verified_full_month_policy_replicate_budgets=count, checked_spatial_designs=spatial_designs,
                  verified_visit_day_quota_and_list_results=scheduled,
                  independently_reconstructed_station_month_policy_losses=spatial_losses,
                  main_text_checks=checks, main_text_criteria_met=all(checks.values()))
    (RESULTS/"verification.json").write_text(json.dumps(result, indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
