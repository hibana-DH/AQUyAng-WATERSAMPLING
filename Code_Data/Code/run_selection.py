"""Recompute a sampling sequence from public covariates and historical training."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path

import pandas as pd

from sampling_opt.model import GaussianProcess
from sampling_opt.selection import BASELINE, PRIMARY, Routes, load_coverage, select

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--pool", type=int, choices=(1000, 2000, 4000, 8000, 16000), default=16000)
    parser.add_argument("--samples", type=int, default=400)
    parser.add_argument("--method", choices=(PRIMARY, BASELINE), default=PRIMARY)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    inputs = ROOT / "Data/UQInputs"
    config = json.loads((ROOT / "Code/config.json").read_text("utf-8"))
    training = pd.read_csv(inputs / "training_2023.csv")
    candidates = pd.read_csv(inputs / f"bank{args.bank}_candidate_features.csv").iloc[:args.pool].copy()
    targets = pd.read_csv(inputs / "planning_targets.csv")
    gp = GaussianProcess(training, candidates, targets)
    covers, weights = load_coverage(inputs / f"bank{args.bank}_coverage.npz")
    chosen, trace = select(args.method, candidates, gp, (covers[:args.pool], weights),
                           Routes(candidates, config["depot"]), args.samples)
    output = args.output or ROOT / "Data/Recomputed/selection"
    output.mkdir(parents=True, exist_ok=True)
    name = f"bank{args.bank}_pool{args.pool}_{args.method}_{args.samples}"
    pd.DataFrame(trace).to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    (output / f"{name}.json").write_text(json.dumps(chosen), encoding="utf-8")
    print(output / f"{name}.csv")


if __name__ == "__main__":
    main()
