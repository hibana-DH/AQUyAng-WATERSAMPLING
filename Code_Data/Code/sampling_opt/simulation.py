"""Frozen finite Gaussian truth models for paired simulation evaluation."""
from __future__ import annotations

import math
import numpy as np

from .model import NOISE


class GaussianTruth:
    def __init__(self, gp, scenario, number, features=512, draws=256):
        self.scenario, self.features, self.draws = scenario, features, draws
        half = features//2
        rng = np.random.default_rng(2026101880+number)
        self.space_omega = rng.normal(size=(2, half))/scenario["space"]
        self.feature_omega = rng.normal(size=(5, half))/scenario["feature"]
        self.phase_space = rng.uniform(0, 2*np.pi, half)
        self.phase_feature = rng.uniform(0, 2*np.pi, half)
        self.B = self.phi(gp.train_x)
        self.inv = np.linalg.inv(self.B @ self.B.T+NOISE*np.eye(len(self.B)))
        self.mean_coeff = self.B.T @ self.inv @ gp.train_y
        rng = np.random.default_rng(2026101890+number)
        original = rng.normal(size=(features, draws))
        historical_noise = rng.normal(size=(len(self.B), draws))*math.sqrt(NOISE)
        self.centered = original-self.B.T @ self.inv @ (self.B @ original+historical_noise)

    def phi(self, x):
        half = self.features//2
        space = np.cos(x[0] @ self.space_omega+self.phase_space)*math.sqrt(
            2*self.scenario["space_weight"]/half)
        feature = np.cos(x[1] @ self.feature_omega+self.phase_feature)*math.sqrt(
            2*(1-self.scenario["space_weight"])/half)
        return np.c_[space, feature]

    def covariance_diagonal(self, error_operator):
        R = error_operator @ self.B.T
        return (np.sum(error_operator**2, axis=1)-np.sum((R @ self.inv)*R, axis=1))


def physical_blocks(frame, extent):
    x = np.clip(((frame.longitude.to_numpy()-extent["min_longitude"])/
                 (extent["max_longitude"]-extent["min_longitude"])*3).astype(int), 0, 2)
    y = np.clip(((frame.latitude.to_numpy()-extent["min_latitude"])/
                 (extent["max_latitude"]-extent["min_latitude"])*2).astype(int), 0, 1)
    return x+3*y


def evaluate(gp, truth, scenario, phi_e, phi_s, mean_e, mean_s, selected,
             truth_mean_e, truth_mean_s, measurement_noise):
    n = len(selected)
    K = gp.selected_cov(selected)+NOISE*np.eye(n)
    A = np.linalg.solve(K, gp.cross[:, selected].T).T
    bias = mean_e+A @ (truth_mean_s[selected]-mean_s[selected])-truth_mean_e
    D = phi_e-A @ phi_s[selected]
    variance = truth.covariance_diagonal(D)+scenario["new_noise"]*np.sum(A**2, axis=1)
    expected = float(np.mean(bias**2+variance))
    error = bias[:, None]-D @ truth.centered+A @ measurement_noise[selected]
    return expected, np.mean(error**2, axis=0), np.mean(abs(error), axis=0)
