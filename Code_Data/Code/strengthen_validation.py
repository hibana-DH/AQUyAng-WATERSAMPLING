"""Training-only interval calibration and independent, budget-matched checks.

All selection sequences and the primary selection rule are held fixed.
New outputs are written under Data/StrengthenedValidation. Runs use one BLAS
thread and check a 1.5 GiB working-set ceiling. No original database is edited.
"""
from __future__ import annotations

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import ctypes
import json
import math
from pathlib import Path
from statistics import NormalDist
import sys
import time

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "Data/UQInputs"
OUT = ROOT / "Data/StrengthenedValidation"
OUT.mkdir(parents=True, exist_ok=True)
CFG = json.loads((ROOT / "Code/config.json").read_text(encoding="utf-8"))
from sampling_opt.model import GaussianProcess, NOISE, FEATURES, composite_values, xy
from sampling_opt.selection import PRIMARY, BASELINE, Routes, load_coverage

INFO = "information_route"
FRACTIONS = (.1, .2, .3, .5)
NOMINAL = (.5, .6, .7, .8, .9, .95)
SCENARIOS = (
    dict(name="local_point_sources", length_m=5000., width_m=1000., activation=False),
    dict(name="long_transport", length_m=20000., width_m=3000., activation=False),
    dict(name="rainfall_triggered", length_m=10000., width_m=2000., activation=True),
)
START = time.monotonic()


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT / name, index=False, encoding="utf-8-sig")


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2),
                           encoding="utf-8")


def memory():
    if os.name == "nt":
        from ctypes import wintypes

        class Mem(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                        ("peak", ctypes.c_size_t), ("working", ctypes.c_size_t),
                        ("qpp", ctypes.c_size_t), ("qpc", ctypes.c_size_t),
                        ("qnp", ctypes.c_size_t), ("qnc", ctypes.c_size_t),
                        ("page", ctypes.c_size_t), ("peakpage", ctypes.c_size_t)]
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi")
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(Mem), wintypes.DWORD]
        m = Mem()
        m.cb = ctypes.sizeof(m)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),
                                         ctypes.byref(m), m.cb):
            raise ctypes.WinError()
        peak, working = m.peak, m.working
    else:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
        working = peak
    if working > 1.5 * 1024**3:
        raise MemoryError("Working-set ceiling of 1.5 GiB exceeded.")
    return round(peak / 1024**2, 1)


def calibration():
    """Six spatial folds inside 2023; 2024 responses never set the quantiles."""
    h = pd.read_csv(INPUT / "training_2023.csv")
    loncuts = np.quantile(h.longitude, [1/3, 2/3])
    latcut = float(h.latitude.median())
    block = np.searchsorted(loncuts, h.longitude.to_numpy(), side="right")
    block += 3 * (h.latitude.to_numpy() >= latcut)
    scores = []
    for b in sorted(set(block)):
        train = h.loc[block != b].reset_index(drop=True)
        held = h.loc[block == b].reset_index(drop=True)
        gp = GaussianProcess(train, held, held)
        mean = gp.y_mean + gp.y_std * (gp.target_train @ gp.inv @ gp.train_y)
        sd = gp.y_std * np.sqrt(np.diag(gp.target_cov) + NOISE)
        truth = composite_values(train, held)
        for sid, actual, pred, s in zip(held.spatial_point_id, truth, mean, sd):
            scores.append(dict(spatial_point_id=sid, calibration_block=int(b),
                               train_n=len(train), prediction=float(pred),
                               truth=float(actual), predictive_sd=float(s),
                               normalized_absolute_error=float(abs(actual-pred)/s)))
    score = pd.DataFrame(scores)
    assert len(score) == 87 and np.isfinite(score.normalized_absolute_error).all()
    save("historical_calibration_scores.csv", score)
    order = np.sort(score.normalized_absolute_error.to_numpy())
    quantiles = {}
    qrows = []
    for p in NOMINAL:
        rank = min(len(order), math.ceil((len(order)+1)*p))
        q = float(order[rank-1])
        quantiles[p] = q
        qrows.append(dict(nominal=p, normalized_error_quantile=q,
                          finite_sample_rank=rank, calibration_n=len(order),
                          normal_multiplier=NormalDist().inv_cdf((1+p)/2)))
    save("historical_calibration_quantiles.csv", qrows)

    public = pd.read_csv(
        ROOT / "Data/OriginalProcessed/point_planning_scores.csv",
        usecols=["spatial_point_id", "sampling_year", "latitude", "longitude", *FEATURES])
    public = public.loc[public.sampling_year.eq(2024)].sort_values(
        "spatial_point_id").reset_index(drop=True)
    evaluator = pd.read_csv(ROOT / "Data/ReplayAudit/evaluator_2024_truth.csv")
    gp = GaussianProcess(h, public, public)
    plans = pd.read_csv(ROOT / "Data/ReplayAudit/frozen_empirical_sequences.csv")
    plans.method = plans.method.replace({"field_coverage_route": PRIMARY})
    plans = plans.loc[plans.method.isin((PRIMARY, BASELINE))]
    truth_by_id = evaluator.set_index("candidate_index").observed_composite
    mean0 = gp.target_train @ gp.inv @ gp.train_y
    mean_s = gp.cand_train @ gp.inv @ gp.train_y
    rows, pointrows = [], []
    for plan in plans.itertuples():
        seq = np.asarray(json.loads(plan.selection_indices), int)
        held = evaluator.loc[evaluator.heldout_block.eq(plan.heldout_block)]
        ti = held.candidate_index.to_numpy(int)
        assert not np.isin(seq, ti).any()
        y = (truth_by_id.loc[seq].to_numpy()-gp.y_mean)/gp.y_std
        chol = np.linalg.cholesky(gp.selected_cov(seq)+NOISE*np.eye(len(seq)))
        z = np.linalg.solve(chol, gp.cross[:, seq].T).T
        alpha = np.linalg.solve(chol, y-mean_s[seq])
        for frac in FRACTIONS:
            n = math.ceil(frac*(85-len(held)))
            pred = gp.y_mean+gp.y_std*(mean0[ti]+z[ti, :n] @ alpha[:n])
            variance = np.maximum(np.diag(gp.target_cov)[ti]-(z[ti, :n]**2).sum(1), 0)
            sd = gp.y_std*np.sqrt(variance+NOISE)
            actual = held.observed_composite.to_numpy()
            error = np.abs(pred-actual)
            for sid, pr, tr, s in zip(held.spatial_point_id, pred, actual, sd):
                pointrows.append(dict(heldout_block=int(plan.heldout_block),
                                      method=plan.method, budget_fraction=frac,
                                      spatial_point_id=sid, prediction=float(pr),
                                      truth=float(tr), predictive_sd=float(s)))
            for p in NOMINAL:
                for label, q in (("direct_GP", NormalDist().inv_cdf((1+p)/2)),
                                 ("historical_spatial_calibration", quantiles[p])):
                    halfwidth = q*sd
                    miss = np.maximum(error-halfwidth, 0)
                    interval_score = 2*halfwidth+2/(1-p)*miss
                    rows.append(dict(
                        heldout_block=int(plan.heldout_block), method=plan.method,
                        budget_fraction=frac, nominal=p, interval=label,
                        n_heldout=len(held), actual_coverage=float(np.mean(error <= halfwidth)),
                        mean_width=float(np.mean(2*halfwidth)),
                        interval_score=float(np.mean(interval_score))))
    result = pd.DataFrame(rows)
    save("calibrated_interval_by_block.csv", result)
    save("chemical_replay_point_predictions.csv", pointrows)
    summary = result.groupby(["method", "budget_fraction", "nominal", "interval"],
                             as_index=False)[["actual_coverage", "mean_width",
                                               "interval_score"]].mean()
    save("calibrated_interval_summary.csv", summary)
    dump("calibration_protocol.json", dict(
        training_year=2023, calibration_n=87, historical_spatial_folds=6,
        longitude_cuts=loncuts.tolist(), latitude_cut=latcut,
        rank_rule="min(n,ceil((n+1)*nominal))",
        score="abs(out_of_fold_error)/out_of_fold_observation_predictive_sd",
        evaluation_year=2024, outer_blocks=6, evaluation_points=85,
        evaluation_responses_used_to_set_quantiles=False,
        scope="Empirical calibration check under spatial and temporal shift",
        claimed_distribution_free_spatial_coverage_guarantee=False,
        peak_MiB=memory()))
    print(summary.loc[summary.method.eq(PRIMARY) & summary.nominal.isin((.9, .95))]
          .to_string(index=False), flush=True)


def chemistry_sensitivity():
    """Use the author's 1 microgram/L scale as a substitution scenario."""
    observed = pd.read_csv(ROOT / "Data/BaseReplay/replay_observed.csv")
    raw = pd.read_csv(ROOT / "Data/OriginalProcessed/chemistry_master_long.csv")
    raw = raw.loc[raw.modality.eq("ICP") & raw.matrix.eq("water")
                  & raw.spatial_point_id.notna()].copy()
    rows = []
    for year, frame in observed.groupby("sampling_year"):
        frame = frame.sort_values("spatial_point_id").reset_index(drop=True)
        baseline_c = composite_values(frame, frame)
        k = math.ceil(.2*len(frame))
        baseline = set(np.argsort(-(frame.S_visible.to_numpy()+.25*baseline_c),
                                   kind="stable")[:k])
        for replacement in (0., .5, 1.):
            t = raw.loc[raw.sampling_year.eq(year)].copy()
            t.loc[t.h_flag.eq(1), "value"] = replacement
            by_element = t.groupby(["spatial_point_id", "analyte"]).value.median()
            metal = np.log1p(by_element.clip(lower=0)).groupby(level=0).mean()
            new = frame.copy()
            original = new.metal_burden_raw.copy()
            new["metal_burden_raw"] = new.spatial_point_id.map(metal)
            no_flag = ~frame.spatial_point_id.isin(
                t.loc[t.h_flag.eq(1), "spatial_point_id"])
            common = no_flag & original.notna() & new.metal_burden_raw.notna()
            max_diff = float(np.max(abs(original[common]-new.loc[common, "metal_burden_raw"])))
            assert max_diff < 1e-10, max_diff
            c = composite_values(new, new)
            selected = set(np.argsort(-(new.S_visible.to_numpy()+.25*c),
                                      kind="stable")[:k])
            rows.append(dict(
                sampling_year=int(year), substitution_ug_L=replacement,
                evaluation_n=len(frame), priority_n=k,
                top20_Jaccard=len(selected & baseline)/len(selected | baseline),
                changed_members=k-len(selected & baseline),
                mean_absolute_C_change=float(np.mean(abs(c-baseline_c))),
                maximum_C_change=float(np.max(abs(c-baseline_c))),
                unchanged_unflagged_metal_max_difference=max_diff))
    save("nondetect_substitution_sensitivity.csv", rows)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def information_route_sequence(gp, candidates, routes, count=400):
    """Information-aware ablation with the same shortlist and route rule."""
    cross, diagonal = gp.cross.copy(), gp.diag.copy()
    factors = np.empty((len(candidates), count))
    ids = candidates.spatial_point_id.to_numpy(str)
    sequence = []
    for step in range(count):
        gain = np.mean(cross**2, axis=0)/(diagonal+NOISE)
        if sequence:
            gain[sequence] = -np.inf
        shortlist = np.lexsort((ids, -gain))[:3]
        cost = routes.insertion(shortlist, sequence)
        point = int(shortlist[np.lexsort((ids[shortlist], cost))[0]])
        sequence.append(point)
        column = gp.column(point)
        if step:
            column -= factors[:, :step] @ factors[point, :step]
        den = float(diagonal[point]+NOISE)
        target = cross[:, point].copy()
        cross -= np.outer(target, column)/den
        diagonal = np.maximum(diagonal-column**2/den, 0)
        factors[:, step] = column/math.sqrt(den)
        if (step+1) % 100 == 0:
            print(f"information-route baseline {step+1}/400; RAM {memory()} MiB",
                  flush=True)
    return sequence


def baselines():
    h = pd.read_csv(INPUT / "training_2023.csv")
    planning = pd.read_csv(INPUT / "planning_targets.csv")
    rows = []
    for bank in range(3):
        for pool in (8000, 16000):
            candidates = pd.read_csv(INPUT / f"bank{bank}_candidate_features.csv").iloc[:pool]
            gp = GaussianProcess(h, candidates, planning)
            seq = information_route_sequence(gp, candidates,
                                             Routes(candidates, CFG["depot"]))
            rows.append(dict(bank=bank, candidate_pool_size=pool, method=INFO,
                             repetition=0, selection_indices=json.dumps(seq)))
            save("information_route_sequences.csv", rows)
            print("baseline complete", bank, pool, flush=True)


def terrain_directions(latlon):
    with np.load(OUT / "terrain_3arcsec.npz") as data:
        dem = data["elevation_m"]
    col = np.clip(np.rint((latlon[:, 1]-103)*1200).astype(int), 1, dem.shape[1]-2)
    row = np.clip(np.rint((31-latlon[:, 0])*1200).astype(int), 1, dem.shape[0]-2)
    east = -(dem[row, col+1]-dem[row, col-1])/(2*111195.08/1200*
                                                            math.cos(math.radians(30.5)))
    north = -(dem[row-1, col]-dem[row+1, col])/(2*111195.08/1200)
    norm = np.hypot(east, north)
    flat = ~np.isfinite(norm) | (norm < 1e-6)
    east[flat], north[flat], norm[flat] = 1., -1., math.sqrt(2.)
    return np.c_[east/norm, north/norm], flat


def mechanistic_field(frame, scenario, draws=128, seed_base=2026102020):
    """Independent positive-source fields with terrain-directed transport."""
    raw = frame[FEATURES].to_numpy(float)
    for j in range(raw.shape[1]):
        raw[~np.isfinite(raw[:, j]), j] = np.nanmedian(raw[:, j])
    # Features are public covariates. Piecewise thresholds break the RBF family.
    built, roads, rain = raw[:, 0], raw[:, 2], raw[:, 4]
    background = .4*(built > .1)+.25*np.log1p(np.maximum(roads, 0))+.3*(rain > 40)
    coords = xy(frame[["latitude", "longitude"]].to_numpy())
    rain_ref = pd.read_csv(INPUT / "evaluation_targets.csv")
    refxy = xy(rain_ref[["latitude", "longitude"]].to_numpy())
    values = np.empty((len(frame), draws))
    source_rows = []
    number = next(i for i, s in enumerate(SCENARIOS) if s["name"] == scenario["name"])
    for draw in range(draws):
        rng = np.random.default_rng(seed_base+1000*number+draw)
        latlon = np.c_[rng.uniform(CFG["extent"]["min_latitude"],
                                  CFG["extent"]["max_latitude"], 32),
                      rng.uniform(CFG["extent"]["min_longitude"],
                                  CFG["extent"]["max_longitude"], 32)]
        direction, flat = terrain_directions(latlon)
        origin = xy(latlon)
        nearest = ((origin[:, None]-refxy[None])**2).sum(2).argmin(1)
        rain_source = rain_ref.antecedent_precip_7d_mm.to_numpy()[nearest]
        load = rng.lognormal(mean=1., sigma=.7, size=32)
        if scenario["activation"]:
            load *= np.where(rain_source >= 40, 2., .25)
        delta = coords[:, None]-origin[None]
        along = np.sum(delta*direction[None], axis=2)
        across = delta[:, :, 0]*(-direction[None, :, 1])+delta[:, :, 1]*direction[None, :, 0]
        downstream = np.maximum(along, 0)
        widening = 1+downstream/scenario["length_m"]
        width2 = scenario["width_m"]**2*widening
        plume = np.exp(-downstream/scenario["length_m"]-across**2/(2*width2))
        plume *= (along >= 0)*load[None]/np.sqrt(widening)
        dilution = 1+np.maximum(rain_source, 0)/50
        values[:, draw] = background+np.sum(plume/dilution[None], axis=1)
        for i in range(32):
            source_rows.append(dict(scenario=scenario["name"], realization=draw,
                                    source=i, latitude=latlon[i, 0], longitude=latlon[i, 1],
                                    east_direction=direction[i, 0], north_direction=direction[i, 1],
                                    flat_fallback=bool(flat[i]), load=load[i],
                                    rainfall_mm=rain_source[i]))
    return values, source_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("calibration", "chemistry", "baselines", "all"),
                        default="all")
    args = parser.parse_args()
    jobs = {"calibration": calibration, "chemistry": chemistry_sensitivity,
            "baselines": baselines}
    for name, job in jobs.items():
        if args.stage in ("all", name):
            job()
    print("Finished; peak working set", memory(), "MiB", flush=True)


if __name__ == "__main__":
    main()
