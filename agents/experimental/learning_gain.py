"""Small pre-intervention predictor of verified controller-learning gain.

The target is the deterministic assessment score after a specified update
minus the reference score. Features must be available before the proposed
trial; observed trial outcome or its realized residual is not a feature.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GainRidge:
    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: float
    ridge: float

    def predict(self, features):
        x = np.asarray(features, dtype=float)
        if x.shape[-1:] != self.center.shape or not np.isfinite(x).all():
            raise ValueError("Expected finite registered feature vector")
        return self.intercept + ((x - self.center) / self.scale) @ self.coefficients


def fit_gain(features, gains, *, ridge=1.0):
    """Fit with train-only normalization and an unpenalized intercept."""
    x = np.asarray(features, dtype=float)
    y = np.asarray(gains, dtype=float)
    if x.ndim != 2 or y.shape != (len(x),) or len(x) < 2:
        raise ValueError("Need aligned features and learning-gain labels")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Inputs, labels and positive regularizer must be finite")
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.
    z = (x - center) / scale
    intercept = float(y.mean())
    coefficients = np.linalg.solve(z.T @ z + ridge * np.eye(z.shape[1]),
                                   z.T @ (y - intercept))
    return GainRidge(center, scale, coefficients, intercept, ridge)
