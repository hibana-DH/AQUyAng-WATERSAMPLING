"""Independently reconstruct the paired endpoints from the official chemistry records."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from verify_results import official_rows, check_route, distance_matrix


def weights(z, k):
    cut = sorted(z.values(), reverse=True)[k-1]
    tied = [s for s in z if z[s] == cut]
    part = (k - sum(v > cut for v in z.values())) / len(tied)
    return {s: (1 if v > cut else part if v == cut else 0) for s, v in z.items()}


def audit(root, results):
    raw, ids = official_rows()
    assert len(ids) == 81
    offsets = {s:i for i, s in enumerate(ids)}
    station_fold = {s:i%5+1 for i,s in enumerate(sorted(ids, key=lambda s: (hashlib.sha256(s.encode()).digest(),s)))}
    historical = np.array([[np.log1p(raw[y,m][s]) for s in ids] for y in (2023,2024) for m in range(1,13)])
    q = (np.arange(24)%12)//3
    prior = np.stack([np.median(historical[q==j],axis=0) for j in range(4)])
    cov0 = np.cov((historical-prior[q]).T)
    cov = (cov0 + np.diag(np.diag(cov0)))/2 + np.eye(len(ids))*1e-8
    meta = pd.read_csv(root/"02_data/station_crosswalk.csv")
    meta = meta[meta.common_station & meta.year.eq(2025)].set_index("station").loc[ids]
    designs = pd.read_csv(results/"fold_audits.csv",keep_default_na=False)
    saved = pd.read_csv(results/"heldout_predictions.csv").set_index(["month","fold","policy","station"])
    assert len(designs) == 300 and len(saved) == 4860 and saved.index.is_unique
    check = []
    for row in designs.itertuples():
        m, f, p = row.month, row.fold, row.policy
        eligible = [s for s in ids if station_fold[s] != f]
        target = [s for s in ids if station_fold[s] == f]
        audited = row.audited_order.split("|") if row.audited_order else []
        k = row.k
        assert len(eligible) == row.eligible and len(target) == row.heldout and k == 13
        assert len(audited) == len(set(audited)) == row.audits == (0 if p == "history" else 13)
        assert set(audited) <= set(eligible)
        z = {s:np.log1p(raw[2025,m][s]) for s in ids}
        b = prior[(m-1)//3]
        current = {s:z[s] if s in audited else b[offsets[s]] for s in eligible}
        reference = {s:z[s] for s in eligible}
        rank = lambda d: sorted(d,key=lambda s:(-d[s],s))[:k]
        a, t = rank(current), rank(reference)
        assert (a,t) == (row.predicted_list.split("|"),row.reference_list.split("|"))
        hits = len(set(a)&set(t))
        w1,w2 = weights(current,k), weights(reference,k)
        tie = sum(w1[s]*w2[s] for s in eligible)/k
        assert hits == row.recovered and abs(hits/k-row.recall)<1e-11 and abs(tie-row.tie_recall)<1e-11
        coords = meta.loc[eligible,["latitude","longitude"]].to_numpy()
        d = distance_matrix(np.vstack([coords,np.median(coords,axis=0)]))
        km = check_route(audited,{s:i for i,s in enumerate(eligible)},d)
        assert abs(km-row.route_km)<1e-8
        assert meta.loc[audited,"river"].nunique() == row.rivers
        i, j = [offsets[s] for s in audited], [offsets[s] for s in target]
        pred = b[j].copy()
        if audited:
            residual = np.array([z[s] for s in audited])-b[i]
            pred += cov[np.ix_(j,i)] @ np.linalg.solve(cov[np.ix_(i,i)],residual)
        yy = np.array([z[s] for s in target])
        sq = (yy-pred)**2
        expected = saved.loc[[(m,f,p,s) for s in target]]
        np.testing.assert_allclose(expected[["observed_log1p","predicted_log1p","sq_error"]].to_numpy(),
                                   np.column_stack([yy,pred,sq]), rtol=0, atol=2e-11)
        check.append(dict(month=m,policy=p,recall=hits/k,tie_recall=tie,route_km=km,
                          sum_loss=sq.sum(),n=len(target)))
    per = pd.DataFrame(check).groupby(["policy","month"])
    means = per[["recall","tie_recall","route_km"]].mean()
    means["rmse_log"] = np.sqrt(per.sum_loss.sum()/per.n.sum())
    ref = pd.read_csv(results/"monthly.csv").set_index(["policy","month"]).reindex(means.index)
    np.testing.assert_allclose(means,ref[means.columns],rtol=0,atol=1e-8)
    agg = means.groupby("policy").mean()
    ref = pd.read_csv(results/"summary.csv").set_index("policy").reindex(agg.index)
    np.testing.assert_allclose(agg,ref[agg.columns],rtol=0,atol=1e-8)
    print("Verified against official CSVs: 300 lists and routes; 4,860 held-out observations, predictions and losses; 60 monthly summaries.")


if __name__ == "__main__":
    parent = Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser()
    parser.add_argument("--results",type=Path,default=parent.parent/"FigureInputs/Hong_Kong_Paired_Endpoints")
    args=parser.parse_args()
    audit(parent,args.results)
