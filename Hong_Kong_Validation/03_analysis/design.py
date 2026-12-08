"""Shared training, geographic and monthly-comparison routines for the Hong Kong replay."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "02_data", ROOT / "06_results"
RANDOM_REPEATS = 100


def save(table, folder, filename):
    folder.mkdir(exist_ok=True, parents=True)
    table.to_csv(folder / filename, index=False, float_format="%.12g", encoding="utf-8-sig", lineterminator="\n")


def load_data(substitution="half"):
    all_rows = pd.read_csv(DATA / "station_months.csv", parse_dates=["first_date", "last_date"])
    frame = all_rows[all_rows.common_station].copy()
    frame["quarter"] = (frame.month - 1) // 3 + 1
    frame["z"] = np.log1p(frame[f"nitrate_{substitution}_mgN_L"])
    frame = frame[frame.z.notna()]
    assert not frame.duplicated(["year", "month", "station"]).any()
    return frame[frame.year.isin([2023, 2024])].copy(), frame[frame.year.eq(2025)].copy()


def fitted_priors(train, station_ids, seasonal=True):
    assert set(train.year.unique()) <= {2023, 2024}
    annual = train.groupby("station").z.median().reindex(station_ids)
    quarter = train.groupby(["station", "quarter"]).z.median().unstack().reindex(station_ids)
    if not seasonal:
        return pd.DataFrame({q: annual for q in range(1, 5)})
    for q in range(1, 5):
        quarter[q] = quarter[q].fillna(annual)
    return quarter[[1, 2, 3, 4]]


def attach_prior(rows, priors):
    lookup = priors.rename_axis(index="station", columns="quarter").stack()
    return lookup.reindex(pd.MultiIndex.from_frame(rows[["station", "quarter"]])).to_numpy()


def train_boundary(train, ids, seasonal=True):
    priors = fitted_priors(train, ids, seasonal)
    parts = []
    for held_year in (2023, 2024):
        calibration = train.loc[train.year.ne(held_year)]
        held = train.loc[train.year.eq(held_year), ["year", "month", "quarter", "station", "z"]].copy()
        held["training_prediction"] = attach_prior(held, fitted_priors(calibration, ids, seasonal))
        held["error"] = held.z - held.training_prediction
        parts.append(held)
    errors = pd.concat(parts, ignore_index=True)
    pools = {q: np.sort(part.error.dropna().to_numpy()) for q, part in errors.groupby("quarter")}
    return priors, pools, errors


def random_seed(*parts):
    text = "|".join(map(str, ("HK-20261206", *parts))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "big")


class Geography:
    """Equal river weights and great-circle distance from/addition to a common closed tour."""

    def __init__(self, meta):
        self.ids = meta.station.to_numpy()
        assert np.array_equal(self.ids, np.sort(self.ids))
        self.rivers = meta.river.to_numpy()
        coords = meta[["latitude", "longitude"]].to_numpy(float)
        self.depot = len(coords)
        radians = np.radians(np.vstack([coords, np.median(coords, axis=0)]))
        lat, lon = radians.T
        hav = (np.sin((lat[:, None] - lat) / 2) ** 2 +
               np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2)
        self.distance = 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(hav, 0, 1)))


class Tour:
    def __init__(self, geo):
        self.geo = geo
        self.order = [geo.depot, geo.depot]
        self.selected = []
        self.rivers = set()

    def costs(self, indices):
        d = self.geo.distance
        left, right = np.array(self.order[:-1]), np.array(self.order[1:])
        increments = d[np.ix_(indices, left)] + d[np.ix_(indices, right)] - d[left, right]
        return np.maximum(increments, 0)

    def cheapest(self, available):
        cost = self.costs(available).min(axis=1)
        return int(available[np.lexsort((self.geo.ids[available], np.round(cost, 10)))[0]])

    def explore(self, available):
        anchors = self.selected or [self.geo.depot]
        nearest = self.geo.distance[np.ix_(available, anchors)].min(axis=1)
        return int(available[np.lexsort((self.geo.ids[available], -np.round(nearest, 10)))[0]])

    def coverage_candidates(self, available):
        fresh = np.array([self.geo.rivers[i] not in self.rivers for i in available])
        return available[fresh] if fresh.any() else available

    def add(self, index):
        increments = self.costs([index])[0]
        edge = int(np.argmin(np.round(increments, 10)))
        self.order.insert(edge + 1, index)
        self.selected.append(index)
        self.rivers.add(self.geo.rivers[index])
        return float(increments[edge])

    def length(self):
        return float(self.geo.distance[self.order[:-1], self.order[1:]].sum())


def paired_summary(deltas):
    """Descriptive interval; resample 3 consecutive months circularly, keep month pairs together."""
    values = np.array(deltas, dtype=float)
    assert values.shape == (12,)
    rng = np.random.default_rng(random_seed("3-month-block-interval"))
    starts = rng.integers(12, size=(10000, 4))
    idx = (starts[:, :, None] + np.arange(3)) % 12
    means = values[idx].mean(axis=(1, 2))
    lo, hi = np.quantile(means, [.025, .975])
    return dict(mean_delta=values.mean(), block_low=lo, block_high=hi,
                wins=int((values > 1e-9).sum()), ties=int((np.abs(values) <= 1e-9).sum()),
                losses=int((values < -1e-9).sum()))
