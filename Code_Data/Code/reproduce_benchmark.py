"""Replay frozen noncumulative plans; regenerate model and synthetic results."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from sampling_opt.model import GaussianProcess, variance_curve
from sampling_opt.selection import BASELINE, PRIMARY, Routes, load_coverage
from sampling_opt.simulation import GaussianTruth, physical_blocks, evaluate

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "Data/UQInputs"
RESULTS = ROOT / "Data/Recomputed"
CONFIG = json.loads((ROOT / "Code/config.json").read_text("utf-8"))


def write(name, rows):
    pd.DataFrame(rows).to_csv(RESULTS / name, index=False, encoding="utf-8-sig")


def model():
    training = pd.read_csv(INPUTS / "training_2023.csv")
    targets = pd.read_csv(INPUTS / "evaluation_targets.csv")
    plans = pd.read_csv(INPUTS / "frozen_sampling_sequences.csv")
    rows = []
    for bank in range(3):
        candidates = pd.read_csv(INPUTS / f"bank{bank}_candidate_features.csv")
        gp = GaussianProcess(training, candidates, targets)
        covers, weights = load_coverage(INPUTS / f"bank{bank}_coverage.npz")
        routes = Routes(candidates, CONFIG["depot"])
        for plan in plans.loc[plans.bank.eq(bank)].itertuples():
            sequence = json.loads(plan.selection_indices)
            for item in variance_curve(gp, sequence, CONFIG["budgets"]):
                chosen = sequence[:item["budget"]]
                union = np.unique(np.concatenate([covers[i] for i in chosen]))
                route = (routes.tour(chosen)[0] if plan.method in (PRIMARY, BASELINE) or
                         plan.repetition < 8 else np.nan)
                rows.append(dict(bank=bank, candidate_pool_size=plan.candidate_pool_size,
                                 method=plan.method, repetition=plan.repetition,
                                 budget_fraction=item["budget"]/plan.candidate_pool_size,
                                 coverage_weight=float(weights[union].sum()),
                                 straight_line_tour_km=route, **item))
        print(f"model replay complete: bank {bank}", flush=True)
    write("model_per_layout.csv", rows)
    data = pd.DataFrame(rows)
    summary = data.groupby(["bank", "candidate_pool_size", "method", "budget", "budget_fraction"],
                           as_index=False)[[
                               "integrated_variance", "normalized_variance",
                               "initial_integrated_variance", "coverage_weight",
                               "straight_line_tour_km"]].mean()
    summary["risk_layouts"] = summary.method.map(lambda m: 32 if m in ("random", "spatial_stratified") else 1)
    summary["cost_layouts"] = summary.method.map(lambda m: 8 if m in ("random", "spatial_stratified") else 1)
    write("model_by_bank.csv", summary)
    paired = []
    for key, group in summary.groupby(["bank", "candidate_pool_size", "budget"]):
        g = group.set_index("method")
        primary = g.loc[PRIMARY]
        for comparator in (BASELINE, "random", "spatial_stratified"):
            other = g.loc[comparator]
            paired.append(dict(
                bank=key[0], candidate_pool_size=key[1], budget=key[2],
                budget_fraction=key[2]/key[1], comparator=comparator,
                variance_reduction_pct=100*(1-primary.integrated_variance/other.integrated_variance),
                route_ratio=primary.straight_line_tour_km/other.straight_line_tour_km,
                primary_coverage_weight=primary.coverage_weight,
                comparator_coverage_weight=other.coverage_weight))
    write("model_comparisons.csv", paired)


def synthetic():
    training = pd.read_csv(INPUTS / "training_2023.csv")
    targets = pd.read_csv(INPUTS / "evaluation_targets.csv")
    plans = pd.read_csv(INPUTS / "frozen_sampling_sequences.csv")
    plans = plans.loc[plans.method.isin((PRIMARY, BASELINE)) & plans.candidate_pool_size.isin((8000, 16000))]
    exact_rows, draw_rows = [], []
    for bank in range(3):
        candidates = pd.read_csv(INPUTS / f"bank{bank}_candidate_features.csv")
        gp = GaussianProcess(training, candidates, targets)
        mean_e = gp.target_train @ gp.inv @ gp.train_y
        mean_s = gp.cand_train @ gp.inv @ gp.train_y
        be, bs = physical_blocks(targets, CONFIG["extent"]), physical_blocks(candidates, CONFIG["extent"])
        for number, scenario in enumerate(CONFIG["scenarios"]):
            truth = GaussianTruth(gp, scenario, number)
            phi_e, phi_s = truth.phi(gp.target_x), truth.phi(gp.cand_x)
            shift_e = .2+.35*np.where(be % 2 == 0, 1, -1) if scenario["shift"] else 0.
            shift_s = .2+.35*np.where(bs % 2 == 0, 1, -1) if scenario["shift"] else 0.
            truth_mean_e = phi_e @ truth.mean_coeff+shift_e
            truth_mean_s = phi_s @ truth.mean_coeff+shift_s
            rng = np.random.default_rng(2026101910+bank*100+number)
            noise = rng.normal(size=(len(candidates), 256))*math.sqrt(scenario["new_noise"])
            for plan in plans.loc[plans.bank.eq(bank)].itertuples():
                sequence = json.loads(plan.selection_indices)
                for budget in (100, 200, 400):
                    selected = np.asarray(sequence[:budget], int)
                    expected, mse, mae = evaluate(
                        gp, truth, scenario, phi_e, phi_s, mean_e, mean_s, selected,
                        truth_mean_e, truth_mean_s, noise)
                    identity = dict(bank=bank, candidate_pool_size=plan.candidate_pool_size,
                                    method=plan.method, budget=budget,
                                    budget_fraction=budget/plan.candidate_pool_size,
                                    scenario=scenario["name"])
                    exact_rows.append(dict(**identity, expected_mse=expected,
                                           simulated_mean_mse=float(mse.mean()),
                                           simulated_mean_mae=float(mae.mean())))
                    draw_rows.extend(dict(**identity, realization=i, mse=float(mse[i]), mae=float(mae[i]))
                                     for i in range(256))
            print(f"synthetic replay: bank {bank}, {scenario['name']}", flush=True)
    write("synthetic_expected_accuracy.csv", exact_rows)
    write("synthetic_per_realization.csv", draw_rows)
    exact, draws = pd.DataFrame(exact_rows), pd.DataFrame(draw_rows)
    rng = np.random.default_rng(2026101821)
    paired = []
    for key, group in draws.groupby(["bank", "candidate_pool_size", "budget", "scenario"]):
        pivot = group.pivot(index="realization", columns="method", values="mse")
        p, b = pivot[PRIMARY].to_numpy(), pivot[BASELINE].to_numpy()
        bootstrap = rng.integers(0, 256, size=(1000, 256))
        lower, upper = np.quantile(100*(1-p[bootstrap].mean(axis=1)/b[bootstrap].mean(axis=1)), [.025, .975])
        ex = exact
        for col, value in zip(["bank", "candidate_pool_size", "budget", "scenario"], key):
            ex = ex.loc[ex[col].eq(value)]
        ex = ex.set_index("method")
        paired.append(dict(
            bank=key[0], candidate_pool_size=key[1], budget=key[2], scenario=key[3],
            budget_fraction=key[2]/key[1],
            expected_mse_reduction_pct=100*(1-ex.loc[PRIMARY, "expected_mse"]/ex.loc[BASELINE, "expected_mse"]),
            simulated_mse_reduction_pct=100*(1-p.mean()/b.mean()),
            simulated_reduction_MC95_low=float(lower), simulated_reduction_MC95_high=float(upper)))
    write("synthetic_comparisons.csv", paired)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "model", "synthetic"), default="all")
    args = parser.parse_args()
    if args.stage in ("all", "model"):
        model()
    if args.stage in ("all", "synthetic"):
        synthetic()


if __name__ == "__main__":
    main()
