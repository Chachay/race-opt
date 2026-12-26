"""Small, masked, local response fits for the fixed-policy diagnostic.

Each model is conditioned on one observed anchor and intervention duration.
Its independent variable is the *requested* input direction, available before
the trial. Actual clipped residuals remain diagnostics, not predictive inputs.
No model is trained on withheld directions or generalized to unseen contexts.
"""

from dataclasses import dataclass

import numpy as np


def features(commands, scale, degree):
    u = np.asarray(commands, dtype=np.float64)
    if u.shape[-1:] != (2,) or not np.isfinite(u).all():
        raise ValueError("Expected finite two-channel requested commands")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Command scale must be finite and positive")
    d = u / scale
    if degree == 1:
        return d
    if degree == 2:
        x, y = d[..., 0], d[..., 1]
        # No constant term: by construction F(0) = 0.
        return np.stack((x, y, x * x, x * y, y * y), axis=-1)
    raise ValueError("Only linear and quadratic local fits are supported")


@dataclass(frozen=True)
class LocalResponseModel:
    coefficients: np.ndarray  # (sample time, feature, response channel)
    fitted_mask: np.ndarray   # absent times have no identified model
    training_samples: np.ndarray
    ranks: np.ndarray
    command_scale: float
    degree: int
    ridge: float

    def predict(self, requested_command):
        design = features(requested_command, self.command_scale, self.degree)
        if design.ndim != 1:
            raise ValueError("predict expects one requested command")
        prediction = np.einsum("f,tfc->tc", design, self.coefficients)
        prediction[~self.fitted_mask] = np.nan
        return prediction


def fit_local_response(commands, responses, *, command_scale=0.15, degree=1, ridge=0.01):
    """Ridge fit per elapsed-time sample, respecting missing/terminated rows.

    responses has shape (trial, sample time, response channel). Missing rows
    are NaNs. A model is fitted only if its feature design is full rank.
    No cross-time imputation, no intercept, and no test inputs to fit().
    """
    x = features(np.asarray(commands, dtype=np.float64), command_scale, degree)
    y = np.asarray(responses, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 3 or x.shape[0] != y.shape[0]:
        raise ValueError("Commands and responses must align on training trials")
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and positive")
    n_times, channels = y.shape[1:]
    n_features = x.shape[1]
    coefficients = np.full((n_times, n_features, channels), np.nan)
    fitted = np.zeros(n_times, dtype=bool)
    counts = np.zeros(n_times, dtype=int)
    ranks = np.zeros(n_times, dtype=int)
    regularizer = ridge * np.eye(n_features)
    for t in range(n_times):
        mask = np.isfinite(y[:, t, :]).all(axis=1)
        design = x[mask]
        counts[t] = len(design)
        if len(design) == 0:
            continue
        ranks[t] = np.linalg.matrix_rank(design)
        if ranks[t] != n_features:
            continue
        coefficients[t] = np.linalg.solve(
            design.T @ design + regularizer,
            design.T @ y[mask, t, :],
        )
        fitted[t] = True
    return LocalResponseModel(coefficients, fitted, counts, ranks,
                              float(command_scale), degree, float(ridge))
