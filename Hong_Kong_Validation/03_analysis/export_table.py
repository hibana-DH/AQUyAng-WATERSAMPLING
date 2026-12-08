"""Create Supplementary Table 39 with both sampling schedules from the full-precision results."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "06_results"


def main():
    free = pd.read_csv(OUT / "priority/monthly_metrics.csv").query("scenario=='primary' and budget_pct==20").copy()
    fixed = pd.read_csv(OUT / "calendar/monthly_metrics.csv")
    free["schedule"] = "Flexible monthly pool"
    fixed["schedule"] = "Historical visit days"
    for part in (free,fixed):
        part["recovery_pct"] = 100 * part.recall
        part["tie_weighted_recovery_pct"] = 100 * part.tie_recall
    functions = dict(months=("month","nunique"), mean_audits=("audited","mean"), reference_list_size=("k","mean"),
                     mean_recovered_stations=("recovered","mean"), mean_recovery_pct=("recovery_pct","mean"),
                     tie_weighted_recovery_pct=("tie_weighted_recovery_pct","mean"),
                     mean_route_proxy_km=("route_km","mean"), mean_river_labels_audited=("rivers_audited","mean"))
    table = pd.concat([free,fixed]).groupby(["schedule","policy"],as_index=False).agg(**functions)
    table["eligible_stations_monthly"] = int(free.n.iloc[0])
    names = {"boundary_route":"Boundary + route","boundary_only":"Boundary only",
             "random":"Random","coverage_route":"Coverage + route","maximin":"Spatial maximin","history":"Historical prior only"}
    table["policy"] = table.policy.map(names)
    table.to_csv(OUT/"Supplementary_Table_39.csv",index=False,float_format="%.8f",encoding="utf-8-sig",lineterminator="\n")


if __name__=="__main__":
    main()
