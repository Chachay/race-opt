"""Controlled self-imitation update for a learning-value diagnostic.

Use the actual actions of the agent's *own* trial, preserving its original
network mean on the measured reference trajectory. Do not gate on trial
score in this diagnostic: doing so would preclude testing whether initially
worse trials can teach useful behavior. This is a provisional common updater,
not a claim of a superior from-scratch learning algorithm.
"""
from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np
import torch


@dataclass(frozen=True)
class UpdateConfig:
    learning_rate: float = 3e-4
    gradient_steps: int = 10
    preserve_weight: float = 1.0

    def __post_init__(self):
        if (not math.isfinite(self.learning_rate) or self.learning_rate <= 0
                or not isinstance(self.gradient_steps, int) or self.gradient_steps < 1
                or not math.isfinite(self.preserve_weight) or self.preserve_weight < 0):
            raise ValueError("Invalid updater configuration")


def raw_targets(raw_mean, nominal_action, applied_action):
    """Minimum-change raw target whose clipping yields the observed action.

    When nominal and applied actions agree, retain the original raw mean
    (including saturation). Otherwise the applied action is the nearest
    admissible raw target. This avoids an artificial update merely because
    an unbounded mean was already clipped at the action limit.
    """
    if not (raw_mean.shape == nominal_action.shape == applied_action.shape):
        raise ValueError("Raw, nominal and applied actions must align")
    if not torch.isfinite(raw_mean).all() or not torch.isfinite(nominal_action).all() or not torch.isfinite(applied_action).all():
        raise ValueError("Expected finite action values")
    if not torch.allclose(raw_mean.clamp(-1, 1), nominal_action, atol=1e-6, rtol=0.):
        raise ValueError("Frozen controller does not reproduce recorded nominal actions")
    if torch.any(applied_action.abs() > 1.000001):
        raise ValueError("Applied actions must be within the normalized action space")
    changed = applied_action != nominal_action
    target = torch.where(changed, applied_action, raw_mean)
    if not torch.allclose(target.clamp(-1, 1), applied_action, atol=1e-6, rtol=0.):
        raise ValueError("Raw target does not reproduce applied action")
    return target, changed


def _features(rollout, parameter):
    return torch.as_tensor(np.asarray([s.canonical for s in rollout.samples[:-1]]),
                           dtype=parameter.dtype, device=parameter.device)


def _actions(rollout, name, parameter):
    return torch.as_tensor(np.asarray([getattr(t, name) for t in rollout.transitions]),
                           dtype=parameter.dtype, device=parameter.device)


def _mse(prediction, target):
    return torch.mean((prediction - target) ** 2)


def update_from_trial(base_policy, reference, trial, *, config=UpdateConfig()):
    """Return an independent updated actor and update-only diagnostics.

    No simulator interaction and no decision using a later deployment result.
    Full-batch fixed-step Adam from a fresh optimizer for every trial. The
    entire measured trial is included, but unchanged actions preserve the
    base raw mean. Regularization uses the independently measured reference.
    """
    original_id = base_policy.fingerprint()
    if (reference.reference_id is not None or trial.reference_id != reference.rollout_id
            or not trial.prefix_matched or trial.condition != reference.condition
            or trial.policy_id != original_id or reference.steps < 1 or trial.steps < 1):
        raise ValueError("Update requires a matched trial from this exact frozen policy")
    if any(any(r != 0. for r in t.actual_residual) for t in reference.transitions):
        raise ValueError("Reference must have no actual residual")
    candidate = deepcopy(base_policy).train()
    candidate.requires_grad_(True)
    parameter = next(candidate.parameters())
    trial_x = _features(trial, parameter)
    reference_x = _features(reference, parameter)
    nominal = _actions(trial, "nominal_action", parameter)
    applied = _actions(trial, "applied_action", parameter)
    with torch.no_grad():
        base_trial = candidate(trial_x)
        base_reference = candidate(reference_x)
        target, changed = raw_targets(base_trial, nominal, applied)
        # Also verify the recorded baseline action contract.
        raw_targets(base_reference, _actions(reference, "nominal_action", parameter),
                    _actions(reference, "applied_action", parameter))
        initial_imitation = float(_mse(base_trial, target))
        initial_action_rmse = float(torch.sqrt(_mse(base_trial.clamp(-1, 1), applied)))
    performed_steps = 0
    if bool(changed.any()):
        optimizer = torch.optim.Adam(candidate.parameters(), lr=config.learning_rate)
        for _ in range(config.gradient_steps):
            optimizer.zero_grad()
            imitation = _mse(candidate(trial_x), target)
            preserve = _mse(candidate(reference_x), base_reference)
            loss = imitation + config.preserve_weight * preserve
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite update loss")
            loss.backward()
            optimizer.step()
            performed_steps += 1

    candidate.eval()
    with torch.no_grad():
        after = candidate(trial_x)
        drift = candidate(reference_x)
        metrics = {
            "gradient_steps": performed_steps,
            "trial_state_count": trial.steps,
            "reference_state_count": reference.steps,
            "changed_action_components": int(changed.sum()),
            "initial_imitation_mse": initial_imitation,
            "final_imitation_mse": float(_mse(after, target)),
            "initial_trial_action_rmse": initial_action_rmse,
            "final_trial_action_rmse": float(torch.sqrt(_mse(after.clamp(-1, 1), applied))),
            "reference_raw_mean_rmse": float(torch.sqrt(_mse(drift, base_reference))),
            "reference_action_rmse": float(torch.sqrt(_mse(drift.clamp(-1, 1), base_reference.clamp(-1, 1)))),
            "initial_policy_id": original_id,
            "candidate_policy_id": candidate.fingerprint(),
        }
    if base_policy.fingerprint() != original_id:
        raise RuntimeError("The original controller changed during the cloned update")
    return candidate, metrics
