"""Historical Gaussian process; no regional/cumulative term in the objective."""
from __future__ import annotations

import math
import warnings

import numpy as np

FEATURES = [
    "built_up_fraction", "building_area_fraction", "road_density_km_per_km2",
    "slope_degrees_horn_3x3", "antecedent_precip_7d_mm"]
CHEMISTRY = ["metal_burden_raw", "toc_positive", "tc_positive", "ic_positive", "ph_deviation"]
NOISE = .25


def composite_values(training, frame):
    """Training-only median/IQR calibration, clipped to [-3,3]; >=2 domains."""
    raw = training[CHEMISTRY].to_numpy(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        center = np.nanmedian(raw, axis=0)
        scale = np.nanpercentile(raw, 75, axis=0)-np.nanpercentile(raw, 25, axis=0)
        sd = np.nanstd(raw, axis=0)
    center = np.where(np.isfinite(center), center, 0.)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, sd)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.)
    z = np.clip((frame[CHEMISTRY].to_numpy(float)-center)/scale, -3, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        carbon = np.nanmean(z[:, 1:4], axis=1)
        domains = np.c_[z[:, 0], carbon, z[:, 4]]
        value = np.nanmean(domains, axis=1)
    value[np.isfinite(domains).sum(axis=1) < 2] = np.nan
    return value


def xy(coords):
    coords = np.asarray(coords, float)
    return np.c_[coords[:, 1]*111195.08*math.cos(math.radians(30.5)),
                 coords[:, 0]*111195.08]


def kernel(x, z, chunk=128):
    """Exact two-component RBF, in row blocks to cap temporary array memory."""
    result = np.empty((len(x[0]), len(z[0])))
    for start in range(0, len(x[0]), chunk):
        end = min(start+chunk, len(x[0]))
        ds = ((x[0][start:end, None]-z[0][None])**2).sum(axis=2)
        de = ((x[1][start:end, None]-z[1][None])**2).sum(axis=2)
        result[start:end] = .5*np.exp(-ds/2)+.5*np.exp(-de/10)
    return result


class GaussianProcess:
    def __init__(self, training, candidates, targets):
        raw = training[FEATURES].to_numpy(float)
        self.feature_mean, self.feature_std = np.nanmean(raw, axis=0), np.nanstd(raw, axis=0)
        self.feature_std[self.feature_std < 1e-12] = 1.
        self.train_x, self.cand_x, self.target_x = map(self.transform, (training, candidates, targets))
        y = composite_values(training, training)
        if not np.isfinite(y).all():
            raise ValueError("Every historical training response must have >=2 chemical domains.")
        self.y_mean, self.y_std = float(y.mean()), float(y.std())
        self.train_y = (y-self.y_mean)/self.y_std
        self.inv = np.linalg.inv(kernel(self.train_x, self.train_x)+NOISE*np.eye(len(training)))
        self.cand_train = kernel(self.cand_x, self.train_x)
        self.target_train = kernel(self.target_x, self.train_x)
        self.cand_hist = self.cand_train @ self.inv
        self.cross = kernel(self.target_x, self.cand_x)-self.target_train @ self.cand_hist.T
        self.diag = np.maximum(1-(self.cand_hist*self.cand_train).sum(axis=1), 0.)
        self.target_cov = kernel(self.target_x, self.target_x)-self.target_train @ self.inv @ self.target_train.T
        self.target_cov = (self.target_cov+self.target_cov.T)/2

    def transform(self, frame):
        raw = frame[FEATURES].to_numpy(float)
        environment = (np.where(np.isfinite(raw), raw, self.feature_mean)-self.feature_mean)/self.feature_std
        return xy(frame[["latitude", "longitude"]].to_numpy(float))/10000, environment

    def column(self, index):
        point = tuple(a[index:index+1] for a in self.cand_x)
        return kernel(self.cand_x, point)[:, 0]-self.cand_hist @ self.cand_train[index]

    def selected_cov(self, selected):
        selected = np.asarray(selected, int)
        x = tuple(a[selected] for a in self.cand_x)
        return kernel(x, x)-self.cand_hist[selected] @ self.cand_train[selected].T

    def posterior_target(self, selected, standardized_observations):
        selected = np.asarray(selected, int)
        old_mean = self.target_train @ self.inv @ self.train_y
        if not len(selected):
            return old_mean, self.target_cov.copy()
        candidate_mean = self.cand_train[selected] @ self.inv @ self.train_y
        K = self.selected_cov(selected)+NOISE*np.eye(len(selected))
        A = np.linalg.solve(K, self.cross[:, selected].T).T
        mean = old_mean+A @ (np.asarray(standardized_observations)-candidate_mean)
        cov = self.target_cov-A @ self.cross[:, selected].T
        return mean, (cov+cov.T)/2


def variance_curve(gp, sequence, budgets):
    """Area-averaged posterior variance; fixed target grid, no cumulative term."""
    selected = np.asarray(sequence, int)
    chol = np.linalg.cholesky(gp.selected_cov(selected)+NOISE*np.eye(len(selected)))
    z = np.linalg.solve(chol, gp.cross[:, selected].T).T
    initial = float(np.trace(gp.target_cov)/len(gp.target_cov))
    # Match the archived equal-area quadrature order.
    drop = np.full(len(z), 1/len(z)) @ (z**2)
    remaining = initial-np.cumsum(drop)
    return [dict(budget=int(k), integrated_variance=float(remaining[k-1]),
                 initial_integrated_variance=initial,
                 normalized_variance=float(remaining[k-1]/initial)) for k in budgets]
