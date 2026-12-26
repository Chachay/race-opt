"""Matched rollout history and fixed-anchor, time-aligned response targets."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

HISTORY_SCHEMA_VERSION = 2


def vector(values):
    return tuple(float(v) for v in values)


@dataclass(frozen=True)
class Intervention:
    """A temporary open-loop residual sequence, in normalized action units.

    Step indices are zero-based. The collector still evaluates the feedback
    controller every step. Candidate sampling/energy limits belong to the
    future exploration policy, not to this data structure.
    """
    start_step: int
    residuals: tuple[tuple[float, float], ...]
    label: str = "probe"

    def __post_init__(self):
        if not isinstance(self.start_step, int) or self.start_step < 0:
            raise ValueError("start_step must be a nonnegative integer")
        data = np.asarray(self.residuals, dtype=np.float64)
        if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] != 2:
            raise ValueError("residuals must have shape (positive steps, 2)")
        if not np.isfinite(data).all():
            raise ValueError("residuals must be finite")
        object.__setattr__(self, "residuals", tuple(vector(row) for row in data))

    @property
    def requested_steps(self):
        return len(self.residuals)

    def residual_at(self, step, support_steps):
        i = step - self.start_step
        if 0 <= i < support_steps:
            return np.asarray(self.residuals[i], dtype=np.float32)
        return np.zeros(2, dtype=np.float32)


@dataclass(frozen=True)
class StateSample:
    time_s: float
    raw: tuple[float, ...]
    canonical: tuple[float, ...]
    margin_m: float

    def __post_init__(self):
        object.__setattr__(self, "raw", vector(self.raw))
        object.__setattr__(self, "canonical", vector(self.canonical))


@dataclass(frozen=True)
class Transition:
    nominal_action: tuple[float, float]
    requested_residual: tuple[float, float]
    command: tuple[float, float]
    applied_action: tuple[float, float]
    actual_residual: tuple[float, float]
    environment_reward: float
    events: dict

    def __post_init__(self):
        for name in ("nominal_action", "requested_residual", "command",
                     "applied_action", "actual_residual"):
            object.__setattr__(self, name, vector(getattr(self, name)))


@dataclass(frozen=True)
class Rollout:
    rollout_id: str
    policy_id: str
    track_id: str
    seed: int
    dt: float
    preview_m: tuple[float, ...]
    lap_time_limit_s: float
    environment_spec: dict
    samples: tuple[StateSample, ...]
    transitions: tuple[Transition, ...]
    outcome: dict
    task_score: float | None
    reference_id: str | None = None
    intervention: Intervention | None = None
    support_steps: int = 0
    prefix_matched: bool | None = None
    step_limit: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "preview_m", vector(self.preview_m))
        object.__setattr__(self, "samples", tuple(self.samples))
        object.__setattr__(self, "transitions", tuple(self.transitions))
        if len(self.samples) != len(self.transitions) + 1:
            raise ValueError("A rollout requires exactly one more state than transitions")
        if self.outcome["steps"] != self.steps:
            raise ValueError("Physical interaction count does not match transitions")
        if self.step_limit is not None:
            if not isinstance(self.step_limit, int) or self.step_limit < 1 or self.steps > self.step_limit:
                raise ValueError("Invalid rollout step limit")
        if self.outcome["status"] == "censored":
            if self.step_limit != self.steps or self.task_score is not None:
                raise ValueError("Censored rollouts cannot claim a terminal task score")
        elif self.task_score is None:
            raise ValueError("Terminal rollouts require a task score")
        if self.reference_id is None:
            if self.intervention is not None or self.support_steps or self.prefix_matched is not None:
                raise ValueError("Reference rollout cannot contain intervention metadata")
        elif self.intervention is None or not 0 < self.support_steps <= self.intervention.requested_steps:
            raise ValueError("Invalid intervention support")

    @property
    def steps(self):
        return len(self.transitions)

    @property
    def actual_intervention_steps(self):
        if self.intervention is None:
            return 0
        return max(0, min(self.support_steps, self.steps - self.intervention.start_step))

    @property
    def actual_residual_energy(self):
        residuals = np.asarray([t.actual_residual for t in self.transitions])
        return float(self.dt * np.sum(residuals ** 2))

    @property
    def condition(self):
        return (self.policy_id, self.track_id, self.seed, self.dt, self.preview_m,
                self.lap_time_limit_s, self.environment_spec)

    @classmethod
    def from_dict(cls, data):
        fields = dict(data)
        fields["samples"] = tuple(StateSample(**s) for s in data["samples"])
        fields["transitions"] = tuple(Transition(**t) for t in data["transitions"])
        if data["intervention"] is not None:
            fields["intervention"] = Intervention(**data["intervention"])
        return cls(**fields)


def matching_prefix(reference, trial, anchor, *, atol=1e-6):
    """Check measured states, time, margin and applied action up to the anchor.

    Failure to reproduce the prefix is logged rather than converted into a
    fictitious matched counterfactual. This is a deterministic simulator check,
    not a stochastic physical-system identification procedure.
    """
    if reference.condition != trial.condition or min(reference.steps, trial.steps) < anchor:
        return False
    for name in ("raw", "canonical", "time_s", "margin_m"):
        a = [getattr(s, name) for s in reference.samples[:anchor + 1]]
        b = [getattr(s, name) for s in trial.samples[:anchor + 1]]
        if not np.allclose(a, b, rtol=0.0, atol=atol):
            return False
    a = [t.applied_action for t in reference.transitions[:anchor]]
    b = [t.applied_action for t in trial.transitions[:anchor]]
    return bool(np.allclose(a, b, rtol=0.0, atol=atol))


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def fixed_anchor_states(raw, anchor_raw):
    """Coordinates in ONE fixed body frame at the reference anchor.

    Outputs [x_m, y_m, yaw_rad, vx_m_s, vy_m_s, yaw_rate_rad_s, progress].
    Local body velocities at each state are rotated into the anchor frame.
    """
    raw = np.asarray(raw, dtype=np.float64)
    anchor_raw = np.asarray(anchor_raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 7 or anchor_raw.shape != (7,):
        raise ValueError("Expected raw race-opt states of length seven")
    dx, dy = raw[:, 0] - anchor_raw[0], raw[:, 1] - anchor_raw[1]
    c, sn = np.cos(anchor_raw[2]), np.sin(anchor_raw[2])
    angle = wrap_angle(raw[:, 2] - anchor_raw[2])
    vx, vy = raw[:, 3], raw[:, 4]
    ca, sa = np.cos(angle), np.sin(angle)
    return np.column_stack((c * dx + sn * dy, -sn * dx + c * dy, angle,
                            ca * vx - sa * vy, sa * vx + ca * vy,
                            raw[:, 5], raw[:, 6]))


@dataclass(frozen=True)
class MotionResponse:
    time_s: np.ndarray
    reference_states: np.ndarray
    trial_states: np.ndarray
    reference_mask: np.ndarray
    trial_mask: np.ndarray
    delta_states: np.ndarray
    delta_score: float | None
    delta_min_margin_m: float | None
    delta_valid_progress: float | None
    delta_lap_time_s: float | None

    @property
    def matched_mask(self):
        return self.reference_mask & self.trial_mask


def motion_response(reference, trial, *, horizon_steps=None):
    """Align post-anchor states on elapsed control time, retaining missing masks.

    A terminated trajectory is never padded with invented states or lap times.
    NaNs in absent state rows are for in-memory analysis only; history JSON
    stores the original variable-length measured trajectories.
    """
    if trial.reference_id != reference.rollout_id or not trial.prefix_matched:
        raise ValueError("A reproducible reference/trial pair is required")
    anchor = trial.intervention.start_step
    if not matching_prefix(reference, trial, anchor):
        raise ValueError("Recorded prefix no longer matches")
    if horizon_steps is None:
        horizon_steps = max(reference.steps, trial.steps) - anchor
    if not isinstance(horizon_steps, int) or horizon_steps < 0:
        raise ValueError("horizon_steps must be a nonnegative integer")
    anchor_raw = reference.samples[anchor].raw

    def aligned(rollout):
        raw = np.asarray([s.raw for s in rollout.samples[anchor:anchor + horizon_steps + 1]])
        values = np.full((horizon_steps + 1, 7), np.nan)
        values[:len(raw)] = fixed_anchor_states(raw, anchor_raw)
        mask = np.arange(horizon_steps + 1) < len(raw)
        return values, mask

    ref, rm = aligned(reference)
    test, tm = aligned(trial)
    delta = test - ref
    delta[rm & tm, 2] = wrap_angle(delta[rm & tm, 2])
    delta[~(rm & tm)] = np.nan
    ref_lap = reference.outcome["best_lap_time"]
    trial_lap = trial.outcome["best_lap_time"]
    # A cutoff is not a whole task outcome. Local response samples remain
    # usable; do not compare partial progress/minimum margin with full laps.
    full_pair = trial.task_score is not None and reference.task_score is not None
    return MotionResponse(
        np.arange(horizon_steps + 1) * reference.dt, ref, test, rm, tm, delta,
        trial.task_score - reference.task_score if full_pair else None,
        trial.outcome["min_margin_m"] - reference.outcome["min_margin_m"] if full_pair else None,
        trial.outcome["valid_progress"] - reference.outcome["valid_progress"] if full_pair else None,
        trial_lap - ref_lap if ref_lap is not None and trial_lap is not None else None,
    )


class History:
    """One record per actual physical rollout; repeated references count once."""

    def __init__(self):
        self._rollouts = {}

    @property
    def rollouts(self):
        return tuple(self._rollouts.values())

    def get(self, rollout_id):
        return self._rollouts[rollout_id]

    def next_id(self):
        return f"rollout-{len(self._rollouts):06d}"

    def append(self, rollout):
        if rollout.rollout_id in self._rollouts:
            raise ValueError("Duplicate rollout ID")
        if rollout.reference_id is not None:
            reference = self.get(rollout.reference_id)
            if reference.reference_id is not None or rollout.condition != reference.condition:
                raise ValueError("Reference must be non-exploratory and condition matched")
            available = reference.steps - rollout.intervention.start_step
            if rollout.support_steps > available:
                raise ValueError("Intervention support exceeds the reference prefix")
            if rollout.prefix_matched != matching_prefix(reference, rollout, rollout.intervention.start_step):
                raise ValueError("Incorrect prefix matching flag")
        self._rollouts[rollout.rollout_id] = rollout

    @property
    def total_steps(self):
        return sum(r.steps for r in self.rollouts)

    @property
    def physical_time_s(self):
        return sum(r.steps * r.dt for r in self.rollouts)

    def response(self, trial_id, *, horizon_steps=None):
        trial = self.get(trial_id)
        if trial.reference_id is None:
            raise ValueError("A trial ID is required, not a reference ID")
        return motion_response(self.get(trial.reference_id), trial, horizon_steps=horizon_steps)

    def save(self, path):
        path = Path(path)
        # Preserve full measured states/outcomes, not just the scalar score.
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps({"schema_version": HISTORY_SCHEMA_VERSION,
                                         "rollouts": [asdict(r) for r in self.rollouts]},
                                        allow_nan=False, separators=(",", ":")) + "\n")
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data["schema_version"] not in (1, HISTORY_SCHEMA_VERSION):
            raise ValueError("Unsupported history schema version")
        history = cls()
        for record in data["rollouts"]:
            history.append(Rollout.from_dict(record))
        return history
