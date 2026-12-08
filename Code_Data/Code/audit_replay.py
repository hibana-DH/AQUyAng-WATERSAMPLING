"""Reanalyse frozen noncumulative plans with the current GP and cost budgets.

This is a retrospective audit of already inspected data, not a new blind trial.
Inputs and the current released algorithm are read-only. All writes are local.
"""
from __future__ import annotations

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "Data/RecomputedReplay"
HERE.mkdir(parents=True, exist_ok=True)
RELEASE = ROOT
ARCHIVE = ROOT
sys.path.insert(0, str(ROOT / "Code"))
from sampling_opt.model import FEATURES, GaussianProcess, NOISE, composite_values
from sampling_opt.selection import Routes

PRIMARY, BASELINE = "information_coverage_route", "coverage_route"
ALIASES = {"field_coverage_route": PRIMARY}
FRACTIONS = (.1, .2, .3, .5)
SAMPLE_COSTS = (100., 500., 1000.)
KM_COSTS = (1.9, 2.1, 2.3)
START = time.monotonic()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def dump(name, value):
    (HERE / name).write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def save(name, rows):
    pd.DataFrame(rows).to_csv(HERE / name, index=False, encoding="utf-8-sig")


def peak_memory():
    from strengthen_validation import memory
    return int(memory() * 1024**2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random-repetitions", type=int, default=32)
    args = parser.parse_args()
    paths = {
        "training": ROOT / "Data/UQInputs/training_2023.csv",
        "public": ROOT / "Data/OriginalProcessed/point_planning_scores.csv",
        "observations": ROOT / "Data/BaseReplay/replay_observed.csv",
        "plans": ROOT / "Data/ReplayAudit/frozen_empirical_sequences.csv",
        "roads": ROOT / "Data/BaseReplay/directed_road_distances_all245.npz",
        "reference": ROOT / "Data/ReplayAudit/archived_empirical_per_block.csv",
        "model_code": ROOT / "Code/sampling_opt/model.py",
        "selection_code": ROOT / "Code/sampling_opt/selection.py",
    }
    before = {str(path): sha(path) for path in paths.values()}
    dump("audit_input_manifest.json", before)
    training = pd.read_csv(paths["training"])
    public = pd.read_csv(
        paths["public"],
        usecols=["spatial_point_id", "sampling_year", "latitude", "longitude", "S_visible", *FEATURES],
    )
    public = public.loc[public.sampling_year.eq(2024)].sort_values(
        "spatial_point_id"
    ).reset_index(drop=True)
    # Evaluation responses are deliberately absent from the candidate frame.
    public = public.drop(
        columns=[c for c in (
            "metal_burden_raw", "toc_positive", "tc_positive", "ic_positive",
            "ph_deviation", "pH_pH_primary", "chemical_observed",
            "chemical_domain_count",
        ) if c in public]
    )
    assert len(training) == 87 and len(public) == 245
    config = json.loads(
        (ROOT / "Code/config.json").read_text(encoding="utf-8")
    )
    gp = GaussianProcess(training, public, public)
    routes = Routes(public, config["depot"])
    with np.load(paths["roads"]) as data:
        roads = data["distances"]
        road_ids = data["ids"].tolist()
    index = {point: i for i, point in enumerate(road_ids)}
    road_map = np.array([0, *[index[s] for s in public.spatial_point_id]])

    # These sequences were frozen in the preceding archived study. No response
    # in this audit is supplied to a selector or used to choose a stopping rule.
    plans = pd.read_csv(paths["plans"])
    plans = plans.loc[
        plans.scope.eq("empirical")
        & plans.method.isin((PRIMARY, BASELINE, "random", "spatial_stratified"))
    ].copy()
    plans["method"] = plans.method.replace(ALIASES)
    plans = plans.loc[
        ~plans.method.isin(("random", "spatial_stratified"))
        | plans.repetition.lt(args.random_repetitions)
    ]
    observations = pd.read_csv(paths["observations"])
    observations = observations.loc[observations.sampling_year.eq(2024)]
    assert len(observations) == 85
    observations = observations.set_index("spatial_point_id")
    evaluator = pd.read_csv(
        ROOT / "Data/ReplayAudit/evaluator_2024_truth.csv"
    ).sort_values("candidate_index")
    truth = composite_values(
        training, observations.loc[evaluator.spatial_point_id].reset_index()
    )
    assert np.max(abs(truth-evaluator.observed_composite.to_numpy())) < 1e-12
    mean0 = gp.target_train @ gp.inv @ gp.train_y
    candidate_mean = gp.cand_train @ gp.inv @ gp.train_y
    diagonal0 = np.diag(gp.target_cov)
    by_index = dict(zip(evaluator.candidate_index, truth))
    rows, observed_points = [], []
    for block, group in plans.groupby("heldout_block"):
        held = evaluator.loc[evaluator.heldout_block.eq(block)]
        held_indices = held.candidate_index.to_numpy(int)
        held_truth = held.observed_composite.to_numpy(float)
        pool_size = len(evaluator)-len(held)
        for plan in group.itertuples():
            sequence = np.array(json.loads(plan.selection_indices), int)
            assert not np.isin(sequence, held_indices).any()
            assert all(int(i) in by_index for i in sequence)
            chol = np.linalg.cholesky(
                gp.selected_cov(sequence)+NOISE*np.eye(len(sequence))
            )
            z = np.linalg.solve(chol, gp.cross[:, sequence].T).T
            revealed = (np.array([by_index[int(i)] for i in sequence])-gp.y_mean)/gp.y_std
            alpha = np.linalg.solve(chol, revealed-candidate_mean[sequence])
            predicted = gp.y_mean+gp.y_std*(
                mean0[:, None]+np.cumsum(z*alpha[None], axis=1)
            )
            variance = np.maximum(diagonal0[:, None]-np.cumsum(z*z, axis=1), 0)
            for count in range(1, len(sequence)+1):
                selected = sequence[:count]
                _, order = routes.tour(selected)
                road_order = road_map[[0, *order, 0]]
                road_km = float(roads[road_order[:-1], road_order[1:]].sum())
                errors = predicted[held_indices, count-1]-held_truth
                sd = gp.y_std*np.sqrt(variance[held_indices, count-1]+NOISE)
                row = dict(
                    heldout_block=int(block), method=plan.method,
                    repetition=int(plan.repetition), n_sampled=count,
                    pool_size=pool_size, n_heldout=len(held), mse=float(np.mean(errors**2)),
                    mae=float(np.mean(abs(errors))), road_km=road_km,
                    nominal90_coverage=float(np.mean(abs(errors) <= 1.6448536269514722*sd)),
                    nominal95_coverage=float(np.mean(abs(errors) <= 1.959963984540054*sd)),
                    latent_variance=float(gp.y_std**2*np.mean(variance[held_indices, count-1])),
                )
                rows.append(row)
                if plan.method in (PRIMARY, BASELINE) and count in {
                    math.ceil(fraction*pool_size) for fraction in FRACTIONS
                }:
                    observed_points.extend(
                        dict(
                            heldout_block=int(block), method=plan.method,
                            n_sampled=count, spatial_point_id=str(sid),
                            prediction=float(pred), truth=float(actual),
                        )
                        for sid, pred, actual in zip(
                            held.spatial_point_id, predicted[held_indices, count-1], held_truth
                        )
                    )
        print(
            f"Recomputed block {block}; peak RAM {peak_memory()/1024**2:.1f} MiB",
            flush=True,
        )
    curves = pd.DataFrame(rows)
    save("historical_prefix_curves.csv", curves)
    save("historical_evaluation_predictions.csv", observed_points)
    equal_rows = []
    for (block, method, rep), group in curves.groupby(
        ["heldout_block", "method", "repetition"]
    ):
        for fraction in FRACTIONS:
            count = math.ceil(fraction*int(group.pool_size.iloc[0]))
            row = group.loc[group.n_sampled.eq(count)].iloc[0].to_dict()
            equal_rows.append(dict(**row, budget_fraction=fraction))
    equal = pd.DataFrame(equal_rows)
    save("historical_equal_count.csv", equal)
    # Average repetitions within a block; six blocks remain the comparison units.
    metrics = ["mse", "mae", "road_km", "nominal90_coverage", "nominal95_coverage"]
    blocks = equal.groupby(
        ["heldout_block", "method", "budget_fraction"], as_index=False
    )[metrics].mean()
    summary = blocks.groupby(["method", "budget_fraction"], as_index=False)[metrics].mean()
    save("historical_equal_count_summary.csv", summary)
    reference = pd.read_csv(paths["reference"])
    reference["method"] = reference.method.replace(ALIASES)
    reference = reference.loc[reference.method.isin((PRIMARY, BASELINE))]
    checked = blocks.merge(
        reference, on=["heldout_block", "method", "budget_fraction"],
        suffixes=("_new", "_old"), validate="one_to_one",
    )
    mse_difference = float(np.max(abs(checked.mse_new-checked.mse_old)))
    road_difference = float(np.max(abs(checked.road_km-checked.road_matrix_tour_km)))
    assert len(checked) == 48
    assert mse_difference < 1e-10 and road_difference < 1e-8

    matched = []
    for block in sorted(curves.heldout_block.unique()):
        in_block = curves.loc[curves.heldout_block.eq(block)]
        baseline = in_block.loc[in_block.method.eq(BASELINE)].sort_values("n_sampled")
        for fraction in FRACTIONS[:3]:
            ref_count = math.ceil(fraction*int(baseline.pool_size.iloc[0]))
            ref = baseline.loc[baseline.n_sampled.eq(ref_count)].iloc[0]
            for sample_cost in SAMPLE_COSTS:
                for km_cost in KM_COSTS:
                    budget = sample_cost*ref_count+km_cost*ref.road_km
                    for (method, rep), group in in_block.groupby(["method", "repetition"]):
                        group = group.sort_values("n_sampled")
                        costs = sample_cost*group.n_sampled.to_numpy()+km_cost*group.road_km.to_numpy()
                        # The budget is known before the evaluator is consulted.
                        over = np.flatnonzero(costs > budget+1e-9)
                        first_over = int(over[0]) if len(over) else len(group)
                        if first_over == 0:
                            matched.append(dict(
                                heldout_block=int(block), method=method, repetition=int(rep),
                                reference_fraction=fraction, sample_cost_cny=sample_cost,
                                km_cost_cny=km_cost, budget_cny=float(budget), status="no_sample_affordable",
                            ))
                            continue
                        row = group.iloc[first_over-1]
                        matched.append(dict(
                            heldout_block=int(block), method=method, repetition=int(rep),
                            reference_fraction=fraction, sample_cost_cny=sample_cost,
                            km_cost_cny=km_cost, budget_cny=float(budget),
                            status="complete" if len(over) else "sequence_cap_censored",
                            n_sampled=int(row.n_sampled), mse=float(row.mse), mae=float(row.mae),
                            road_km=float(row.road_km), spent_cny=float(costs[first_over-1]),
                        ))
    matched = pd.DataFrame(matched)
    save("historical_cost_matched.csv", matched)
    pairs = []
    primary = matched.loc[matched.method.eq(PRIMARY)]
    for row in primary.itertuples():
        comparator = matched.loc[
            matched.heldout_block.eq(row.heldout_block)
            & matched.method.eq(BASELINE)
            & matched.reference_fraction.eq(row.reference_fraction)
            & matched.sample_cost_cny.eq(row.sample_cost_cny)
            & matched.km_cost_cny.eq(row.km_cost_cny)
        ].iloc[0]
        pairs.append(dict(
            heldout_block=row.heldout_block, reference_fraction=row.reference_fraction,
            sample_cost_cny=row.sample_cost_cny, km_cost_cny=row.km_cost_cny,
            budget_cny=row.budget_cny, primary_n=row.n_sampled,
            baseline_n=comparator.n_sampled,
            primary_mse=row.mse, baseline_mse=comparator.mse,
            mse_reduction_pct=float(100*(1-row.mse/comparator.mse)),
            primary_spent=row.spent_cny, baseline_spent=comparator.spent_cny,
            fully_evaluated=row.status == "complete" and comparator.status == "complete",
        ))
    paired = pd.DataFrame(pairs)
    save("historical_cost_paired.csv", paired)
    aggregation = paired.loc[paired.fully_evaluated].groupby(
        ["reference_fraction", "sample_cost_cny", "km_cost_cny"], as_index=False
    ).agg(
        primary_mse=("primary_mse", "mean"), baseline_mse=("baseline_mse", "mean"),
        blocks=("heldout_block", "size"),
        improved_blocks=("mse_reduction_pct", lambda x: int((x > 1e-10).sum())),
        primary_n=("primary_n", "mean"), baseline_n=("baseline_n", "mean"),
    )
    aggregation["mse_reduction_pct"] = 100*(1-aggregation.primary_mse/aggregation.baseline_mse)
    save("historical_cost_summary.csv", aggregation)
    after = {str(path): sha(path) for path in paths.values()}
    assert before == after
    result = dict(
        audit_kind="retrospective recomputation of already inspected frozen plans",
        current_gp_reproduces_archived_primary_and_baseline=True,
        verified_block_budget_records=len(checked),
        maximum_mse_difference=mse_difference, maximum_road_km_difference=road_difference,
        original_inputs_unchanged=True, random_repetitions=args.random_repetitions,
        cost_model="sample_cost * actual sampled count + km_cost * cached directed-road tour",
        sample_cost_status="100/500/1000 CNY are illustrative sensitivity assumptions, not invoices",
        km_cost_status="1.9/2.1/2.3 CNY/km scenario range from the base manuscript",
        same_coverage_achieved_not_enforced=True,
        added_information_aware_baselines_tested=False,
        source_detection_endpoint_tested=False,
        all_full_pipeline_validation_complete=False,
        peak_working_set_bytes=peak_memory(), elapsed_seconds=time.monotonic()-START,
    )
    dump("audit_verification.json", result)
    print(summary.loc[summary.method.isin((PRIMARY, BASELINE))].to_string(index=False))
    print(aggregation.loc[aggregation.km_cost_cny.eq(2.1)].to_string(index=False))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
