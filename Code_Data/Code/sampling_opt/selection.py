"""Coverage eligibility -> integrated variance reduction -> cheapest insertion."""
from __future__ import annotations

import math
import numpy as np

from .model import NOISE

PRIMARY = "information_coverage_route"
BASELINE = "coverage_route"


def load_coverage(path):
    with np.load(path) as data:
        indices, pointers, weights = data["indices"], data["indptr"], data["weights"]
    return [indices[a:b] for a, b in zip(pointers[:-1], pointers[1:])], weights


def spherical_distance(x, y):
    x, y = np.radians(x), np.radians(y)
    h = (np.sin((x[:, None, 0]-y[None, :, 0])/2)**2
         +np.cos(x[:, None, 0])*np.cos(y[None, :, 0])
         *np.sin((x[:, None, 1]-y[None, :, 1])/2)**2)
    return 6371.0088*2*np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def tour_order(indices, distances):
    ids = np.asarray(sorted(indices), int)
    if len(ids) <= 1:
        return ids.tolist()
    d = distances[np.ix_(ids, ids)]
    order = [int(np.argmin(d.sum(axis=1)))]
    available = np.ones(len(ids), bool)
    available[order[0]] = False
    for _ in range(len(ids)-1):
        nxt = int(np.argmin(np.where(available, d[order[-1]], np.inf)))
        order.append(nxt)
        available[nxt] = False
    order = np.asarray(order)
    while True:
        improved = False
        for i in range(1, len(ids)-2):
            js = np.arange(i+2, len(ids))
            a, b, c, e = order[i-1], order[i], order[js-1], order[js]
            better = np.flatnonzero(d[a, c]+d[b, e]-d[a, b]-d[c, e] < -1e-10)
            if len(better):
                j = int(js[better[0]])
                order[i:j] = order[i:j][::-1]
                improved = True
                break
        if not improved:
            return ids[order].tolist()


class Routes:
    def __init__(self, candidates, depot):
        self.coords = np.vstack([[depot["latitude"], depot["longitude"]],
                                 candidates[["latitude", "longitude"]].to_numpy(float)])
        self.cache = {}

    def tour(self, selected):
        # Candidate index i maps to coordinate i+1; depot is zero.
        key = tuple(sorted(int(i)+1 for i in selected))
        if key not in self.cache:
            global_ids = np.asarray([0, *key])
            d = spherical_distance(self.coords[global_ids], self.coords[global_ids])
            order = tour_order(np.arange(1, len(key)+1), d)
            closed = [0, *order, 0]
            self.cache[key] = (float(d[closed[:-1], closed[1:]].sum()),
                               tuple(global_ids[order].tolist()))
        return self.cache[key]

    def insertion(self, candidates, selected):
        _, order = self.tour(selected)
        seq = np.asarray([0, *order, 0], int)
        new = np.asarray(candidates, int)+1
        left = spherical_distance(self.coords[seq[:-1]], self.coords[new])
        right = spherical_distance(self.coords[new], self.coords[seq[1:]]).T
        existing = spherical_distance(self.coords[seq[:-1]], self.coords[seq[1:]]).diagonal()
        return (left+right-existing[:, None]).min(axis=0)


class CoverageState:
    def __init__(self, covers, weights):
        self.covers, self.weights = covers, weights
        self.covered = np.zeros(len(weights), bool)
        lengths = np.asarray([len(c) for c in covers], int)
        self.gains = np.asarray([weights[c].sum() for c in covers])
        cells = np.concatenate(covers)
        candidates = np.repeat(np.arange(len(covers)), lengths)
        order = np.argsort(cells, kind="stable")
        self.candidates = candidates[order]
        self.starts = np.r_[0, np.cumsum(np.bincount(cells, minlength=len(weights)))]

    def update(self, chosen):
        fresh = self.covers[chosen][~self.covered[self.covers[chosen]]]
        for cell in fresh:
            self.gains[self.candidates[self.starts[cell]:self.starts[cell+1]]] -= self.weights[cell]
        self.covered[fresh] = True
        self.gains = np.maximum(self.gains, 0.)


def select(method, candidates, gp, coverage, routes, count, log=print):
    if method not in (PRIMARY, BASELINE):
        raise ValueError(f"Choose {PRIMARY} or {BASELINE}.")
    if not 0 < count < len(candidates):
        raise ValueError("Require 0 < number of samples < candidate pool.")
    state = CoverageState(*coverage)
    ids = candidates.spatial_point_id.to_numpy(str)
    chosen, trace = [], []
    use_information = method == PRIMARY
    if use_information:
        cross, diagonal = gp.cross.copy(), gp.diag.copy()
        factors = np.empty((len(candidates), count))
        weights = np.full(len(cross), 1/len(cross))
    for step in range(count):
        available = np.setdiff1d(np.arange(len(candidates)), chosen)
        gains = state.gains[available]
        eligible = np.flatnonzero(gains >= .9*gains.max()-1e-14)
        if use_information:
            idx = available[eligible]
            information = (weights @ (cross[:, idx]**2))/(diagonal[idx]+NOISE)
            rank = np.lexsort((ids[idx], -information))
            shortlist = eligible[rank[:3]]
        else:
            shortlist = eligible
        cost = routes.insertion(available[shortlist], chosen)
        local = int(shortlist[np.lexsort((ids[available[shortlist]], cost))[0]])
        point = int(available[local])
        exact_gain = float(coverage[1][coverage[0][point][~state.covered[coverage[0][point]]]].sum())
        assert abs(exact_gain-gains[local]) < 1e-12
        trace.append(dict(step=step+1, candidate_index=point, spatial_point_id=ids[point],
                          coverage_gain=exact_gain,
                          insertion_proxy_km=float(cost[np.flatnonzero(shortlist == local)[0]])))
        chosen.append(point)
        state.update(point)
        if use_information:
            column = gp.column(point)
            if step:
                column -= factors[:, :step] @ factors[point, :step]
            den = float(diagonal[point]+NOISE)
            target = cross[:, point].copy()
            cross -= np.outer(target, column)/den
            diagonal = np.maximum(diagonal-column**2/den, 0.)
            factors[:, step] = column/math.sqrt(den)
        if (step+1) % 100 == 0:
            log(f"{method}: {step+1}/{count}", flush=True)
    return chosen, trace
