"""Compare fixed-roster audit budgets and the option to change the targeting rule."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from design import paired_summary, save


HERE = Path(__file__).resolve().parents[1]
KEY = ["policy", "design_budget", "month"]
METRICS = ["audited", "recovered", "recall", "route_km"]


def check_priority(rows, inputs):
    if len(rows) != 216 or rows.duplicated(KEY).any() or not (rows.n.eq(81) & rows.k.eq(17)).all():
        raise ValueError("Expected the three design budgets for six policies in each of 12 months.")
    reps = pd.read_csv(inputs / "primary_replicates.csv")
    expected = reps.groupby(KEY)[METRICS].mean().sort_index()
    pd.testing.assert_frame_equal(rows.set_index(KEY)[METRICS].sort_index(), expected,
                                  check_dtype=False, atol=1e-8, rtol=1e-10)
    counts = reps.groupby(KEY).size().reset_index(name="replicates")
    np.testing.assert_array_equal(counts.replicates, np.where(counts.policy.eq("random"), 100, 1))

    ranks = pd.read_csv(inputs / "primary_lists.csv", keep_default_na=False)
    ranks["design_budget"] = np.ceil(81 * ranks.budget_pct / 100).astype(int)
    stored = rows[rows.policy.ne("random")].merge(ranks, on=KEY, validate="one_to_one")
    if len(stored) != 180:
        raise ValueError("Missing deterministic policy lists.")
    for run in stored.itertuples():
        reference, predicted = (set(s.split("|")) for s in (run.reference_top, run.predicted_top))
        selection = run.audited_in_order.split("|") if run.audited_in_order else []
        if len(reference) != 17 or len(predicted) != 17 or len(reference & predicted) != run.recovered:
            raise ValueError("Priority-list overlap differs from archived recovery.")
        if len(set(selection)) != run.audited or len(selection) != len(set(selection)):
            raise ValueError("Unexpected number of unique visits.")
    np.testing.assert_allclose(rows.recall, rows.recovered / 17, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(rows.audited, np.where(rows.policy.eq("history"), 0, rows.design_budget))


def contrast(rows, name, policy0, budget0, policy1, budget1):
    def monthly(policy, budget):
        group = rows.loc[rows.policy.eq(policy) & rows.design_budget.eq(budget)]
        return group.set_index("month").loc[range(1, 13), METRICS]

    difference = monthly(policy1, budget1) - monthly(policy0, budget0)
    keys = dict(comparison=name, from_policy=policy0, to_policy=policy1,
                from_budget=budget0, to_budget=budget1)
    changes = difference.rename(columns={"audited": "extra_visits", "recovered": "delta_sites",
        "recall": "delta_recovery_pp", "route_km": "delta_route_km"}).reset_index().assign(**keys)
    changes["delta_recovery_pp"] *= 100
    summary = dict(**keys, months=len(changes), extra_visits=changes.extra_visits.mean())
    for field in ("delta_sites", "delta_recovery_pp", "delta_route_km"):
        stats = paired_summary(changes[field])
        summary.update({field: stats["mean_delta"], field+"_low": stats["block_low"],
                        field+"_high": stats["block_high"]})
    return changes, summary


def main(results, out):
    inputs = results / "priority"
    source = pd.read_csv(inputs / "monthly_metrics.csv")
    rows = source.loc[source.scenario.eq("primary") & source.window.eq("full")].copy()
    check_priority(rows, inputs)
    policy_months = rows[KEY + ["budget_pct", "n", "k"] + METRICS].sort_values(KEY)
    levels = (rows.groupby(["policy", "design_budget"], as_index=False)
              .agg(months=("month", "size"), visits=("audited", "mean"), sites=("recovered", "mean"),
                   recovery=("recall", "mean"), route_km=("route_km", "mean")))
    monthly, contrasts = [], []
    for policy in sorted(set(rows.policy) - {"history"}):
        for lower, upper in ((9, 17), (17, 25)):
            changes, summary = contrast(rows, "add_visits", policy, lower, policy, upper)
            monthly.append(changes)
            contrasts.append(summary)
    for target in ("boundary_route", "boundary_only"):
        for starting_budget in (17, 25):
            changes, summary = contrast(rows, "change_rule", "coverage_route", starting_budget, target, 17)
            monthly.append(changes)
            contrasts.append(summary)
    flexible = rows.loc[rows.design_budget.eq(17), ["month", "policy", "recall"]]
    calendar = pd.read_csv(results / "calendar/monthly_metrics.csv")
    schedule = flexible.merge(calendar[["month", "policy", "recall"]], on=["month", "policy"],
                              suffixes=("_month", "_visit_day"), validate="one_to_one")
    if len(schedule) != 72:
        raise ValueError("Incomplete paired monthly schedule records.")
    for name, frame in (("monthly_levels", policy_months), ("levels", levels),
                        ("monthly_contrasts", pd.concat(monthly)), ("contrasts", pd.DataFrame(contrasts)),
                        ("panel_c_schedule", schedule.sort_values(["month", "policy"]))):
        save(frame, out, name + ".csv")
    print(levels.to_string(index=False))
    print(pd.DataFrame(contrasts)[["from_policy", "from_budget", "to_policy", "to_budget",
                                   "delta_sites", "delta_sites_low", "delta_sites_high", "delta_route_km"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "06_results")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.results, args.out)
