"""Frozen revision comparisons, single-threaded and memory bounded.

Run --stage freeze before selection; all subsequent stages require its hash.
The original selector is unchanged. New selectors are explicit comparators.
"""
from __future__ import annotations
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist
import sys
import time
import numpy as np
import pandas as pd
from sampling_opt.model import GaussianProcess, FEATURES, CHEMISTRY, kernel, composite_values, xy
from sampling_opt.selection import CoverageState, Routes, PRIMARY, BASELINE, load_coverage
import strengthen_validation as previous

sys.stdout.reconfigure(encoding="utf-8")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "Data/UQInputs"
OUT = ROOT / "Data/RevisionValidation"
OUT.mkdir(exist_ok=True)
CFG = json.loads((ROOT / "Code/config.json").read_text(encoding="utf-8"))
RATIO, POINT, INFO = "coverage_information_per_cost", "coverage_point_variance_route", "information_route"
SCENARIOS = previous.SCENARIOS
START = time.monotonic()


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / name, index=False, encoding="utf-8-sig")


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def log(text):
    print(f"[{time.monotonic()-START:.1f}s; peak {previous.memory()} MiB] {text}", flush=True)


def rankdata(values):
    values = np.asarray(values, float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), float)
    sorted_values = values[order]
    boundaries = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1])+1, len(values)]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        ranks[order[start:stop]] = (start+stop-1)/2
    return ranks


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def variants():
    return [
        dict(name="default"),
        dict(name="eligibility_0.8", eligibility=.8),
        dict(name="eligibility_1.0", eligibility=1.),
        dict(name="shortlist_1", shortlist=1),
        dict(name="shortlist_5", shortlist=5),
        dict(name="space_5km", length=5000),
        dict(name="space_20km", length=20000),
        dict(name="noise_0.1", noise=.1),
        dict(name="noise_0.5", noise=.5),
        dict(name="river_weight_0.25", river_weight=.25),
        dict(name="river_weight_0.75", river_weight=.75),
        dict(name="extra_mask_0.3", extra_mask=.3),
        dict(name="local_support_250m", support_m=250),
        dict(name="local_support_750m", support_m=750),
    ]


def freeze():
    path = OUT / "protocol.json"
    if path.exists():
        log("Existing frozen protocol retained.")
        return
    protocol = dict(
        created_utc=pd.Timestamp.now(tz="UTC").isoformat(),
        primary_method=PRIMARY, cumulative_objective=False,
        scope="Prospective additional simulation draws; retrospective chemical replay.",
        fixed_main_algorithm=dict(eligibility=.9, shortlist=3, length_m=10000, noise=.25),
        main_design=dict(banks=[0, 1, 2], pools=[8000, 16000], sequence_length=400,
                         reference_counts=[100, 200, 300], equal_counts=[100, 200, 400]),
        comparators=[BASELINE, RATIO, POINT, INFO, "random", "spatial_stratified"],
        random_repetitions=8,
        sample_prices=[100, 500, 1000], travel_price=2.1,
        main_price=500, stopping="First unaffordable single-site prefix",
        final_support_requirement="At least 90% of coverage-route support at its reference prefix",
        final_support_sensitivity=[.85, .9, .95, 1.0],
        primary_endpoint="Paired independent source-field mean squared error at common cost",
        feasibility="Each method must meet the same stated final support requirement; all outcomes retained",
        scenarios=SCENARIOS, draws_per_scenario=128, sources_per_draw=32,
        source_seed=2026102040, noise_seed=2026106040, bootstrap_seed=2026109040,
        bootstrap_unit="Realization resampled jointly across all banks and sizes within scenario",
        high_value_endpoint="MSE at top 10% latent target values within each realization",
        uncertainty_check="Spatial Spearman correlation of latent variance and MC-mean squared error",
        screening=dict(bank=0, pool=4000, count=200, variants=variants()),
        confirmation=dict(bank=0, pools=[8000, 16000], count=400,
                          variants=["eligibility_0.8", "extra_mask_0.3"]),
        sensitivity_selection="Predeclared variants; no variant selected using favorable results",
        memory_limit_GiB=1.5, blas_threads=1,
        chemistry="Same historical calibration for all compared methods; six spatial blocks",
        chemical_target_checks=["C", "complete_three_domain_C", "metal", "carbon",
                                "ph_deviation", "TOC", "TC", "IC"],
        qc_H_rule="Author-specified nondetection status; omit flagged values; 0/.5/1 ug/L sensitivity",
    )
    dump("protocol.json", protocol)
    dump("freeze_hashes.json", dict(protocol=sha(path),
        inputs={p.name: sha(p) for p in INPUT.glob("*") if p.is_file()}))
    log("Protocol and input hashes frozen before new outcomes.")


def check_protocol():
    frozen = json.loads((OUT / "freeze_hashes.json").read_text(encoding="utf-8"))
    assert frozen["protocol"] == sha(OUT / "protocol.json")


class ParameterGP(GaussianProcess):
    def __init__(self, training, candidates, targets, length=10000, noise=.25):
        self.length, self.noise = length, noise
        raw = training[FEATURES].to_numpy(float)
        self.feature_mean, self.feature_std = np.nanmean(raw, 0), np.nanstd(raw, 0)
        self.feature_std[self.feature_std < 1e-12] = 1.
        self.train_x, self.cand_x, self.target_x = map(self.transform, (training, candidates, targets))
        y = composite_values(training, training)
        self.y_mean, self.y_std = float(y.mean()), float(y.std())
        self.train_y = (y-self.y_mean)/self.y_std
        self.inv = np.linalg.inv(kernel(self.train_x, self.train_x)+noise*np.eye(len(training)))
        self.cand_train = kernel(self.cand_x, self.train_x)
        self.target_train = kernel(self.target_x, self.train_x)
        self.cand_hist = self.cand_train @ self.inv
        self.cross = kernel(self.target_x, self.cand_x)-self.target_train @ self.cand_hist.T
        self.diag = np.maximum(1-(self.cand_hist*self.cand_train).sum(1), 0)
        self.target_cov = kernel(self.target_x, self.target_x)-self.target_train @ self.inv @ self.target_train.T
        self.target_cov = (self.target_cov+self.target_cov.T)/2

    def transform(self, frame):
        raw = frame[FEATURES].to_numpy(float)
        e = (np.where(np.isfinite(raw), raw, self.feature_mean)-self.feature_mean)/self.feature_std
        return xy(frame[["latitude", "longitude"]].to_numpy(float))/self.length, e


def select_comparator(method, candidates, gp, coverage, routes, count,
                      eligibility=.9, shortlist=3, sample_price=500):
    state = CoverageState(*coverage)
    ids = candidates.spatial_point_id.to_numpy(str)
    chosen, trace = [], []
    cross, diagonal = gp.cross.copy(), gp.diag.copy()
    factors = np.empty((len(candidates), count))
    available = np.ones(len(candidates), bool)
    for step in range(count):
        pool = np.flatnonzero(available)
        gains = state.gains[pool]
        eligible = pool[gains >= eligibility*gains.max()-1e-14]
        if method == BASELINE:
            shortlist_ids = eligible
            costs = routes.insertion(shortlist_ids, chosen)
            point = int(shortlist_ids[np.lexsort((ids[shortlist_ids], costs))[0]])
        else:
            if method == RATIO:
                info = np.mean(cross[:, eligible]**2, axis=0)/(diagonal[eligible]+gp.noise)
                costs = routes.insertion(eligible, chosen)
                ratio = info/(sample_price+2.1*np.maximum(costs, 0))
                point = int(eligible[np.lexsort((ids[eligible], -ratio))[0]])
            else:
                score = (diagonal[eligible] if method == POINT else
                         np.mean(cross[:, eligible]**2, 0)/(diagonal[eligible]+gp.noise))
                shortlist_ids = eligible[np.lexsort((ids[eligible], -score))[:shortlist]]
                costs = routes.insertion(shortlist_ids, chosen)
                point = int(shortlist_ids[np.lexsort((ids[shortlist_ids], costs))[0]])
        trace.append(dict(step=step+1, candidate_index=point, coverage_gain=float(state.gains[point])))
        state.update(point)
        available[point] = False
        if method != BASELINE:
            column = gp.column(point)
            if step:
                column -= factors[:, :step] @ factors[point, :step]
            den = diagonal[point]+gp.noise
            target = cross[:, point].copy()
            for start in range(0, len(candidates), 1024):
                cross[:, start:start+1024] -= np.outer(target, column[start:start+1024])/den
            diagonal = np.maximum(diagonal-column**2/den, 0)
            factors[:, step] = column/math.sqrt(den)
        chosen.append(point)
        if (step+1) % 100 == 0:
            log(f"{method}: {step+1}/{count}")
    return chosen, trace


def main_plans():
    plans = pd.read_csv(INPUT / "frozen_sampling_sequences.csv")
    plans = plans.loc[plans.candidate_pool_size.isin([8000, 16000]) &
                      (plans.method.isin([PRIMARY, BASELINE]) |
                       (plans.method.isin(["random", "spatial_stratified"]) & plans.repetition.lt(8)))]
    extras = pd.read_csv(ROOT / "Data/StrengthenedValidation/information_route_sequences.csv")
    strong = pd.read_csv(OUT / "strong_sequences.csv")
    return pd.concat([plans, extras, strong], ignore_index=True)


def strong():
    h, t = pd.read_csv(INPUT/"training_2023.csv"), pd.read_csv(INPUT/"planning_targets.csv")
    target = OUT / "strong_sequences.csv"
    rows = pd.read_csv(target).to_dict("records") if target.exists() else []
    for bank in range(3):
        full = pd.read_csv(INPUT / f"bank{bank}_candidate_features.csv")
        cov = load_coverage(INPUT / f"bank{bank}_coverage.npz")
        for size in (8000, 16000):
            public = full.iloc[:size].copy()
            coverage = (cov[0][:size], cov[1])
            gp = ParameterGP(h, public, t)
            for method in (RATIO, POINT):
                if any(r["bank"] == bank and r["candidate_pool_size"] == size and r["method"] == method for r in rows):
                    continue
                seq, trace = select_comparator(method, public, gp, coverage, Routes(public, CFG["depot"]), 400)
                rows.append(dict(bank=bank, candidate_pool_size=size, method=method,
                                 repetition=0, selection_indices=json.dumps(seq)))
                save("strong_sequences.csv", rows)
                save(f"trace_{bank}_{size}_{method}.csv", trace)
                log(f"Saved strong baseline bank={bank}, N={size}, method={method}")
            del gp
            gc.collect()


def curve(gp, seq, coverage, routes, step=1):
    seq = np.asarray(seq, int)
    chol = np.linalg.cholesky(gp.selected_cov(seq)+gp.noise*np.eye(len(seq)))
    z = np.linalg.solve(chol, gp.cross[:, seq].T).T
    initial = np.trace(gp.target_cov)/len(gp.target_cov)
    var = initial-np.cumsum(np.mean(z*z, 0))
    covers, weights = coverage
    covered = np.zeros(len(weights), bool)
    selected_coords = routes.coords[np.r_[0, seq+1]]
    from sampling_opt.selection import spherical_distance
    pairwise = spherical_distance(selected_coords, selected_coords)
    order = [0, 0]
    route = 0.
    rows = []
    for n, i in enumerate(seq, 1):
        point = n
        delta = (pairwise[order[:-1], point] + pairwise[point, order[1:]]
                 - pairwise[order[:-1], order[1:]])
        position = int(np.argmin(delta))
        route += float(delta[position])
        order.insert(position+1, point)
        covered[covers[i]] = True
        if n % step == 0:
            rows.append(dict(n_sampled=n, integrated_variance=float(var[n-1]),
                             normalized_variance=float(var[n-1]/initial),
                             coverage_weight=float(weights[covered].sum()),
                             route_proxy_km=route))
    return rows


def budgets(curves):
    rows = []
    for (bank, size), group in curves.groupby(["bank", "candidate_pool_size"]):
        baseline = group.loc[group.method.eq(BASELINE)].set_index("n_sampled")
        for ref in (100, 200, 300):
            for price in (100, 500, 1000):
                cap = float(price*ref+2.1*baseline.loc[ref, "route_proxy_km"])
                fref = float(baseline.loc[ref, "coverage_weight"])
                for (method, rep), g in group.groupby(["method", "repetition"]):
                    g = g.sort_values("n_sampled")
                    cost = price*g.n_sampled.to_numpy()+2.1*g.route_proxy_km.to_numpy()
                    over = np.flatnonzero(cost > cap+1e-8)
                    stop = int(over[0]) if len(over) else len(g)
                    assert stop > 0 and len(over), (method, ref, size)
                    r = g.iloc[stop-1]
                    rows.append(dict(bank=int(bank), candidate_pool_size=int(size),
                        reference_n=ref, sample_cost_cny=price, method=method,
                        repetition=int(rep), n_sampled=int(r.n_sampled), budget_cny=cap,
                        spent_cny=float(cost[stop-1]), budget_utilization=float(cost[stop-1]/cap),
                        route_proxy_km=float(r.route_proxy_km),
                        integrated_variance=float(r.integrated_variance),
                        coverage_weight=float(r.coverage_weight), baseline_support=fref,
                        coverage_ratio=float(r.coverage_weight/fref),
                        support_feasible=bool(r.coverage_weight >= .9*fref-1e-12)))
    return pd.DataFrame(rows)


def costs():
    h, t = pd.read_csv(INPUT/"training_2023.csv"), pd.read_csv(INPUT/"evaluation_targets.csv")
    plans = main_plans()
    partial = OUT / "pointwise_curves.csv"
    rows = pd.read_csv(partial).to_dict("records") if partial.exists() else []
    done = {(r["bank"], r["candidate_pool_size"], r["method"], r["repetition"]) for r in rows}
    for bank in range(3):
        full = pd.read_csv(INPUT / f"bank{bank}_candidate_features.csv")
        cov = load_coverage(INPUT / f"bank{bank}_coverage.npz")
        for size in (8000, 16000):
            gp = ParameterGP(h, full.iloc[:size], t)
            routes = Routes(full.iloc[:size], CFG["depot"])
            for p in plans.loc[plans.bank.eq(bank) & plans.candidate_pool_size.eq(size)].itertuples():
                if (bank, size, p.method, p.repetition) in done:
                    continue
                seq = json.loads(p.selection_indices)
                result = curve(gp, seq, cov, routes)
                rows.extend(dict(bank=bank, candidate_pool_size=size, method=p.method,
                                 repetition=int(p.repetition), **r) for r in result)
                routes.cache.clear()
                save("pointwise_curves.csv", rows)
                log(f"Pointwise cost bank={bank} N={size} {p.method} rep={p.repetition}")
            del gp
            gc.collect()
    curves = pd.DataFrame(rows)
    matched = budgets(curves)
    save("equal_cost.csv", matched)
    paired = []
    for keys, g in matched.groupby(["bank", "candidate_pool_size", "reference_n", "sample_cost_cny"]):
        group = g.groupby("method").mean(numeric_only=True)
        a = group.loc[PRIMARY]
        for method, b in group.iterrows():
            if method == PRIMARY:
                continue
            paired.append(dict(zip(["bank", "candidate_pool_size", "reference_n", "sample_cost_cny"], keys),
                comparator=method, variance_reduction_pct=100*(1-a.integrated_variance/b.integrated_variance),
                primary_coverage_ratio=a.coverage_ratio, comparator_coverage_ratio=b.coverage_ratio,
                primary_n=a.n_sampled, comparator_n=b.n_sampled))
    save("equal_cost_comparisons.csv", paired)
    feasible = []
    for threshold in (.85, .9, .95, 1.):
        for method, g in matched.loc[matched.sample_cost_cny.eq(500)].groupby("method"):
            feasible.append(dict(threshold=threshold, method=method, designs=len(g),
                feasible=int((g.coverage_ratio >= threshold-1e-12).sum()),
                mean_coverage_ratio=g.coverage_ratio.mean(), min_coverage_ratio=g.coverage_ratio.min()))
    save("support_feasibility.csv", feasible)
    log("Pointwise cost comparisons completed.")


def process():
    h, t = pd.read_csv(INPUT/"training_2023.csv"), pd.read_csv(INPUT/"evaluation_targets.csv")
    plans = main_plans()
    costs = pd.read_csv(OUT/"equal_cost.csv")
    results, spatial, sources = [], [], []
    for bank in range(3):
        full = pd.read_csv(INPUT / f"bank{bank}_candidate_features.csv")
        bp = plans.loc[plans.bank.eq(bank)]
        union = sorted({i for s in bp.selection_indices for i in json.loads(s)})
        index = {v: j for j, v in enumerate(union)}
        gp = ParameterGP(h, full, t)
        frame = pd.concat([h, t, full.iloc[union]], ignore_index=True)
        for si, scenario in enumerate(SCENARIOS):
            truth, src = previous.mechanistic_field(frame, scenario, seed_base=2026102040)
            if bank == 0:
                sources.extend(src)
            mu, sd = truth[:len(h)].mean(0), np.maximum(truth[:len(h)].std(0), .1)
            truth = (truth-mu)/sd
            history, actual, samples = truth[:len(h)], truth[len(h):len(h)+len(t)], truth[len(h)+len(t):]
            rng = np.random.default_rng(2026106040+1000*si)
            observed = history+rng.normal(size=history.shape)*.5
            sample_noise = rng.normal(size=(len(full), 128))*.5
            mean0 = gp.target_train @ gp.inv @ observed
            high = actual >= np.quantile(actual, .9, axis=0)
            for p in bp.itertuples():
                seq = np.asarray(json.loads(p.selection_indices), int)
                matched = costs.loc[costs.bank.eq(bank) & costs.candidate_pool_size.eq(p.candidate_pool_size)
                                    & costs.method.eq(p.method) & costs.repetition.eq(p.repetition)]
                wanted = sorted(set(matched.n_sampled) | {100, 200, 400})
                chol = np.linalg.cholesky(gp.selected_cov(seq)+.25*np.eye(len(seq)))
                z = np.linalg.solve(chol, gp.cross[:, seq].T).T
                y = samples[[index[int(i)] for i in seq]]+sample_noise[seq]
                alpha = np.linalg.solve(chol, y-gp.cand_hist[seq] @ observed)
                pred, old = mean0.copy(), 0
                for n in wanted:
                    pred += z[:, old:n] @ alpha[old:n]
                    old = n
                    err2 = (pred-actual)**2
                    mse, high_mse = err2.mean(0), np.sum(err2*high, 0)/high.sum(0)
                    var = np.maximum(np.diag(gp.target_cov)-(z[:, :n]**2).sum(1), 0)
                    tags = ([dict(comparison="equal_count", reference_n=n, sample_cost_cny=0)]
                            if n in (100, 200, 400) else [])
                    tags += [dict(comparison="equal_cost", reference_n=int(r.reference_n),
                                  sample_cost_cny=int(r.sample_cost_cny)) for r in matched.loc[matched.n_sampled.eq(n)].itertuples()]
                    for tag in tags:
                        results.extend(dict(bank=bank, candidate_pool_size=int(p.candidate_pool_size),
                            method=p.method, repetition=int(p.repetition), scenario=scenario["name"],
                            n_sampled=int(n), realization=d, mse=float(mse[d]),
                            high_value_mse=float(high_mse[d]), **tag) for d in range(128))
                    if p.method in (PRIMARY, BASELINE, RATIO, POINT) and n in (100, 200, 400):
                        local_error = err2.mean(1)
                        rho = spearman(var, local_error)
                        spatial.append(dict(bank=bank, candidate_pool_size=int(p.candidate_pool_size),
                            method=p.method, scenario=scenario["name"], n_sampled=n,
                            variance_error_spearman=float(rho), integrated_variance=float(var.mean()),
                            true_mse=float(local_error.mean())))
                        if bank == 0 and p.candidate_pool_size == 16000 and p.method == PRIMARY:
                            save(f"spatial_{scenario['name']}_{n}.csv",
                                 t[["latitude", "longitude"]].assign(variance=var, mean_squared_error=local_error))
            log(f"New independent fields bank={bank}, {scenario['name']}")
        del gp
        gc.collect()
    save("source_fields.csv", sources)
    draws = pd.DataFrame(results)
    save("source_process_draws.csv", draws)
    save("uncertainty_error_spatial.csv", spatial)
    unitkeys = ["bank", "candidate_pool_size", "scenario", "comparison", "reference_n", "sample_cost_cny", "method"]
    draws = draws.groupby(unitkeys+["realization"], as_index=False)[["mse", "high_value_mse", "n_sampled"]].mean()
    save("source_process_summary.csv", draws.groupby(unitkeys, as_index=False).mean(numeric_only=True))
    comp = []
    for keys, g in draws.groupby(unitkeys[:-1]):
        for endpoint in ("mse", "high_value_mse"):
            pivot = g.pivot(index="realization", columns="method", values=endpoint)
            for method in pivot.columns:
                if method == PRIMARY:
                    continue
                comp.append(dict(zip(unitkeys[:-1], keys), comparator=method, endpoint=endpoint,
                    reduction_pct=float(100*(1-pivot[PRIMARY].mean()/pivot[method].mean()))))
    save("source_process_comparisons.csv", comp)
    overall = []
    for keys, g in draws.groupby(["scenario", "comparison", "sample_cost_cny"]):
        for endpoint in ("mse", "high_value_mse"):
            pivot = g.groupby(["realization", "method"])[endpoint].mean().unstack()
            for method in pivot.columns:
                if method == PRIMARY:
                    continue
                a, b = pivot[PRIMARY].to_numpy(), pivot[method].to_numpy()
                rng = np.random.default_rng(2026109040)
                idx = rng.integers(0, len(a), size=(1000, len(a)))
                boot = 100*(1-a[idx].mean(1)/b[idx].mean(1))
                lo, hi = np.quantile(boot, [.025, .975])
                overall.append(dict(zip(["scenario", "comparison", "sample_cost_cny"], keys),
                    comparator=method, endpoint=endpoint, reduction_pct=float(100*(1-a.mean()/b.mean())),
                    mc95_low=lo, mc95_high=hi, paired_realizations=len(a)))
    save("source_process_overall.csv", overall)
    log("New pollution-field evaluation completed.")


def support_variant(cov, variant, size):
    covers, weights = cov[0][:size], cov[1].copy()
    # The archived vector is river length weights (sum=.5), then local area weights.
    nr = int(np.argmin(abs(np.cumsum(weights)-.5)))+1
    assert abs(weights[:nr].sum()-.5) < 1e-8
    if "river_weight" in variant:
        q = variant["river_weight"]
        weights[:nr] *= q/.5
        weights[nr:] *= (1-q)/.5
    if "extra_mask" in variant:
        rng = np.random.default_rng(2026102071)
        keep = rng.random(nr) >= variant["extra_mask"]
        weights[:nr] *= keep
        weights[:nr] *= .5/weights[:nr].sum()
    if "support_m" in variant:
        covers, weights = rebuild_local(covers, weights, nr, size, variant["support_m"])
    return covers, weights


def rebuild_local(covers, weights, nr, size, maximum):
    """Rebuild upstream D8 supports from the archived 3-arcsecond DEM."""
    with np.load(ROOT/"Data/StrengthenedValidation/terrain_3arcsec.npz") as data:
        dem = data["elevation_m"]
    extent = CFG["extent"]
    r0 = math.ceil((31-extent["max_latitude"])*1200)
    r1 = math.floor((31-extent["min_latitude"])*1200)
    c0 = math.ceil((extent["min_longitude"]-103)*1200)
    c1 = math.floor((extent["max_longitude"]-103)*1200)
    z = dem[r0:r1+1, c0:c1+1]
    nrows, ncols = z.shape
    valid = z > -32768
    lat = 31-np.arange(r0, r1+1)/1200
    lon = 103+np.arange(c0, c1+1)/1200
    dy, dx = 111195.08/1200, 111195.08*math.cos(math.radians(30.5))/1200
    down, slope = np.full(z.shape, -1, np.int32), np.zeros(z.shape, np.float32)
    ids = np.arange(z.size, dtype=np.int32).reshape(z.shape)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == dc == 0:
                continue
            ra, rb, ca, cb = max(0, -dr), min(nrows, nrows-dr), max(0, -dc), min(ncols, ncols-dc)
            src, dst = np.s_[ra:rb, ca:cb], np.s_[ra+dr:rb+dr, ca+dc:cb+dc]
            q = (z[src]-z[dst])/math.hypot(dr*dy, dc*dx)
            take = valid[src] & valid[dst] & (q > slope[src])
            slope[src][take], down[src][take] = q[take], ids[dst][take]
    pos = pd.read_csv(INPUT/"bank0_sampling_positions.csv").iloc[:size]
    down = down.ravel()
    supports = []
    for p in pos.itertuples():
        r = int(np.rint((31-p.sampling_latitude)*1200))-r0
        c = int(np.rint((p.sampling_longitude-103)*1200))-c0
        stack, support = [(r*ncols+c, 0.)], []
        while stack:
            cell, distance = stack.pop()
            support.append(cell)
            r, c = divmod(cell, ncols)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == dc == 0:
                        continue
                    rr, cc = r+dr, c+dc
                    d = distance+math.hypot(dr*dy, dc*dx)
                    if 0 <= rr < nrows and 0 <= cc < ncols and d <= maximum:
                        node = rr*ncols+cc
                        if down[node] == cell:
                            stack.append((node, d))
        supports.append(np.asarray(support, int))
    union = np.unique(np.concatenate(supports))
    south = np.maximum(lat-1/2400, extent["min_latitude"])
    north = np.minimum(lat+1/2400, extent["max_latitude"])
    west = np.maximum(lon-1/2400, extent["min_longitude"])
    east = np.minimum(lon+1/2400, extent["max_longitude"])
    north[0], south[-1] = extent["max_latitude"], extent["min_latitude"]
    west[0], east[-1] = extent["min_longitude"], extent["max_longitude"]
    area = (111195.08**2*np.cos(np.radians(lat))*(north-south))[:, None]*(east-west)
    area[~valid] = 0
    local = .5*area.ravel()[union]/area.sum()
    combined = [np.r_[old[old < nr], nr+np.searchsorted(union, new)] for old, new in zip(covers, supports)]
    return combined, np.r_[weights[:nr], local]


def sensitivity():
    h, planning = pd.read_csv(INPUT/"training_2023.csv"), pd.read_csv(INPUT/"planning_targets.csv")
    evaluation = pd.read_csv(INPUT/"evaluation_targets.csv")
    full = pd.read_csv(INPUT/"bank0_candidate_features.csv")
    cov = load_coverage(INPUT/"bank0_coverage.npz")
    output, sequences = [], []
    path = OUT/"sensitivity_sequences.csv"
    if path.exists():
        sequences = pd.read_csv(path).to_dict("records")
    jobs = [(v, 4000, 200, "screening") for v in variants()]
    jobs += [(v, size, 400, "confirmation") for v in variants()
             if v["name"] in ("eligibility_0.8", "extra_mask_0.3") for size in (8000, 16000)]
    archived = pd.read_csv(INPUT/"frozen_sampling_sequences.csv")
    for v, size, count, stage in jobs:
        coverage = support_variant(cov, v, size)
        public = full.iloc[:size]
        kwargs = {k: v[k] for k in ("length", "noise") if k in v}
        gp = ParameterGP(h, public, planning, **kwargs)
        routes = Routes(public, CFG["depot"])
        gp_eval = None
        for method in (PRIMARY, BASELINE):
            old = [r for r in sequences if r["variant"] == v["name"] and r["candidate_pool_size"] == size and r["method"] == method]
            if old:
                seq = json.loads(old[0]["selection_indices"])
            elif v["name"] == "default":
                found = archived.loc[archived.bank.eq(0) & archived.candidate_pool_size.eq(size) & archived.method.eq(method)].iloc[0]
                seq = json.loads(found.selection_indices)[:count]
            else:
                seq, _ = select_comparator(method, public, gp, coverage, routes, count,
                    eligibility=v.get("eligibility", .9), shortlist=v.get("shortlist", 3))
            if not old:
                sequences.append(dict(variant=v["name"], candidate_pool_size=size, method=method,
                                      stage=stage, selection_indices=json.dumps(seq)))
                save("sensitivity_sequences.csv", sequences)
        del gp
        gc.collect()
        gp_eval = ParameterGP(h, public, evaluation, **kwargs)
        for method in (PRIMARY, BASELINE):
            record = next(r for r in sequences if r["variant"] == v["name"] and r["candidate_pool_size"] == size and r["method"] == method)
            seq = json.loads(record["selection_indices"])
            for r in curve(gp_eval, seq, coverage, routes, step=100):
                output.append(dict(variant=v["name"], candidate_pool_size=size, method=method, stage=stage, **r))
        del gp_eval
        gc.collect()
        save("sensitivity_metrics.csv", output)
        log(f"Sensitivity {v['name']}, N={size} complete")
    results = pd.DataFrame(output)
    pairs = []
    for keys, g in results.groupby(["variant", "candidate_pool_size", "n_sampled", "stage"]):
        g = g.set_index("method")
        a, b = g.loc[PRIMARY], g.loc[BASELINE]
        pairs.append(dict(zip(["variant", "candidate_pool_size", "n_sampled", "stage"], keys),
            variance_reduction_pct=100*(1-a.integrated_variance/b.integrated_variance),
            coverage_ratio=a.coverage_weight/b.coverage_weight,
            route_ratio=a.route_proxy_km/b.route_proxy_km))
    save("sensitivity_comparisons.csv", pairs)


def chemistry():
    summary = pd.read_csv(ROOT/"Data/StrengthenedValidation/calibrated_interval_summary.csv")
    same = summary.loc[summary.nominal.isin([.9, .95])].copy()
    save("chemical_same_calibration.csv", same)
    h = pd.read_csv(INPUT/"training_2023.csv")
    public = pd.read_csv(ROOT/"Data/OriginalProcessed/point_planning_scores.csv")
    public = public.loc[public.sampling_year.eq(2024)].sort_values("spatial_point_id").reset_index(drop=True)
    actual = pd.read_csv(ROOT/"Data/BaseReplay/replay_observed.csv")
    actual = actual.loc[actual.sampling_year.eq(2024)].set_index("spatial_point_id").reindex(public.spatial_point_id)
    evaluator = pd.read_csv(ROOT/"Data/ReplayAudit/evaluator_2024_truth.csv")
    plans = pd.read_csv(ROOT/"Data/ReplayAudit/frozen_empirical_sequences.csv")
    plans.method = plans.method.replace({"field_coverage_route": PRIMARY})
    plans = plans.loc[plans.method.isin([PRIMARY, BASELINE])]
    gp = ParameterGP(h, public, public)
    raw_h, raw_a = h[CHEMISTRY].to_numpy(float), actual[CHEMISTRY].to_numpy(float)
    center = np.nanmedian(raw_h, 0)
    scale = np.nanpercentile(raw_h, 75, axis=0)-np.nanpercentile(raw_h, 25, axis=0)
    scale = np.where(scale > 1e-12, scale, np.nanstd(raw_h, 0))
    scale = np.where(scale > 1e-12, scale, 1)
    zh, za = np.clip((raw_h-center)/scale, -3, 3), np.clip((raw_a-center)/scale, -3, 3)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dh, da = np.c_[zh[:, 0], np.nanmean(zh[:, 1:4], 1), zh[:, 4]], np.c_[za[:, 0], np.nanmean(za[:, 1:4], 1), za[:, 4]]
    target_pairs = {
        "C": (composite_values(h, h), composite_values(h, actual)),
        "complete_three_domain_C": (np.where(np.isfinite(dh).all(1), dh.mean(1), np.nan),
                                    np.where(np.isfinite(da).all(1), da.mean(1), np.nan)),
        "metal": (zh[:, 0], za[:, 0]), "carbon": (dh[:, 1], da[:, 1]),
        "ph_deviation": (raw_h[:, 4], raw_a[:, 4]),
        "TOC": (raw_h[:, 1], raw_a[:, 1]), "TC": (raw_h[:, 2], raw_a[:, 2]),
        "IC": (raw_h[:, 3], raw_a[:, 3])}
    rows = []
    for target, (yh, ya) in target_pairs.items():
        valid_h = np.isfinite(yh)
        hx = tuple(v[valid_h] for v in gp.train_x)
        center_y, std_y = np.mean(yh[valid_h]), np.std(yh[valid_h])
        std_y = max(std_y, 1e-9)
        kh = kernel(hx, hx)+.25*np.eye(valid_h.sum())
        cross = kernel(gp.cand_x, hx)
        mean0 = cross @ np.linalg.solve(kh, (yh[valid_h]-center_y)/std_y)
        conditional = kernel(gp.cand_x, gp.cand_x)-cross @ np.linalg.solve(kh, cross.T)
        for p in plans.itertuples():
            seq = np.asarray(json.loads(p.selection_indices), int)
            held = evaluator.loc[evaluator.heldout_block.eq(p.heldout_block)].candidate_index.to_numpy(int)
            held = held[np.isfinite(ya[held])]
            for fraction in (.1, .2, .3, .5):
                count = math.ceil(fraction*(85-(evaluator.heldout_block == p.heldout_block).sum()))
                ids = seq[:count]
                ids = ids[np.isfinite(ya[ids])]
                if not len(held):
                    continue
                m = mean0[held].copy()
                if len(ids):
                    m += conditional[np.ix_(held, ids)] @ np.linalg.solve(
                        conditional[np.ix_(ids, ids)]+.25*np.eye(len(ids)),
                        (ya[ids]-center_y)/std_y-mean0[ids])
                pred = center_y+std_y*m
                rows.append(dict(target=target, method=p.method, heldout_block=int(p.heldout_block),
                    budget_fraction=fraction, evaluated_n=len(held), sampled_valid_n=len(ids),
                    mse=float(np.mean((pred-ya[held])**2)), mae=float(np.mean(abs(pred-ya[held])))))
    save("chemical_targets_by_block.csv", rows)
    table = pd.DataFrame(rows)
    save("chemical_targets_summary.csv", table.groupby(["target", "method", "budget_fraction"], as_index=False).mean(numeric_only=True))
    log("Matched calibration and chemical target checks complete.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["freeze", "strong", "cost", "process", "sensitivity", "chemistry", "all"], required=True)
    args = ap.parse_args()
    if args.stage == "freeze":
        freeze()
        return
    check_protocol()
    for name, func in [("strong", strong), ("cost", costs), ("process", process),
                       ("sensitivity", sensitivity), ("chemistry", chemistry)]:
        if args.stage in (name, "all"):
            func()
    dump(f"run_{args.stage}.json", dict(stage=args.stage, seconds=time.monotonic()-START,
         peak_MiB=previous.memory(), protocol_sha256=sha(OUT/"protocol.json")))


if __name__ == "__main__":
    main()
