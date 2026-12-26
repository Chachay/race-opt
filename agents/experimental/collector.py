"""Collect reference/intervention trajectories through public race-opt I/O."""

from copy import deepcopy
from dataclasses import replace
import hashlib
import json

import numpy as np

from agents.common.observation import canonical_observation
from agents.common.outcome import LapTracker, TaskConfig, center_margin, check_track
from agents.common.reward import race_score
from .history import History, Rollout, StateSample, Transition, matching_prefix, vector
from .policy import FeedbackPolicy


def track_fingerprint(track):
    """A reproducibility signature of sampled public geometry (not a full model)."""
    check_track(track)
    header = dict(L=float(track.L), width_left=float(track.width_left),
                  width_right=float(track.width_right), closed=bool(track.close))
    digest = hashlib.sha256(json.dumps(header, sort_keys=True).encode())
    center = track.sample_center(np.linspace(0.0, track.L, 128, endpoint=False))
    digest.update(np.stack((center["x"], center["y"]), axis=-1).astype("<f8").tobytes())
    return digest.hexdigest()


class FixedPolicyCollector:
    """Reuse one immutable snapshot while comparing deterministic rollouts.

    No simulator snapshots, hidden states, future dynamics, or teacher actions.
    A reference is collected once and can be reused across multiple trials.
    """

    def __init__(self, env, policy: FeedbackPolicy, *, history=None, task=TaskConfig()):
        self.env = env
        self.policy = deepcopy(policy).eval()
        self.policy.requires_grad_(False)
        self.policy_id = self.policy.fingerprint()
        self.history = history if history is not None else History()
        self.task = task
        self.observation = self.policy.observation_config
        self.track_id = track_fingerprint(env.track_view())
        self.environment_spec = self._environment_spec()
        self.dt = float(env.dt)
        if self.dt <= 0 or not np.isfinite(self.dt):
            raise ValueError("The environment must supply a finite positive control period")

    def _environment_spec(self):
        # The public simulator time cap must also match on replay.
        return {**self.env.get_env_spec(),
                "environment_time_limit_s": float(self.env.max_episode_time)}

    def _condition(self, seed):
        return (self.policy_id, self.track_id, seed, self.dt, self.observation.preview_m,
                self.task.lap_time_limit_s, self.environment_spec)

    def collect_reference(self, seed=0, *, max_steps=None):
        return self._rollout(seed, step_limit=max_steps)

    def collect_trial(self, reference_id, intervention, *, horizon_steps=None):
        reference = self.history.get(reference_id)
        if reference.reference_id is not None:
            raise ValueError("Trials must refer to an exploration-free reference")
        if reference.condition != self._condition(reference.seed):
            raise ValueError("Reference has a different policy, task, track, or setup")
        available = reference.steps - intervention.start_step
        if available < 1:
            raise ValueError("Intervention must start before the reference terminates")
        support = min(available, intervention.requested_steps)
        step_limit = None
        if horizon_steps is not None:
            if not isinstance(horizon_steps, int) or horizon_steps < 1:
                raise ValueError("horizon_steps must be a positive integer")
            support = min(support, horizon_steps)
            step_limit = intervention.start_step + horizon_steps
        return self._rollout(reference.seed, reference, intervention, support,
                             step_limit=step_limit)

    def _rollout(self, seed, reference=None, intervention=None, support=0, *,
                 step_limit=None):
        if step_limit is not None and (not isinstance(step_limit, int) or step_limit < 1):
            raise ValueError("step_limit must be a positive integer")
        env, policy = self.env, self.policy
        if policy.fingerprint() != self.policy_id:
            raise RuntimeError("Frozen controller parameters were modified")
        if track_fingerprint(env.track_view()) != self.track_id or self._environment_spec() != self.environment_spec or env.dt != self.dt:
            raise RuntimeError("Environment condition changed during a comparison")
        obs, info = env.reset(seed=seed)
        tracker = LapTracker(env.track_view(), obs, info, 1, self.task)
        policy.reset(env)
        samples, transitions = [], []

        def sample(obs, info):
            return StateSample(float(info["time"]),
                               vector(obs),
                               vector(canonical_observation(env.track_view(), obs, self.observation)),
                               center_margin(env.track_view(), obs, info))

        samples.append(sample(obs, info))
        while not tracker.done and (step_limit is None or len(transitions) < step_limit):
            # The learned policy reacts to the current trial state, not to a
            # replay of reference actions. Residual is independent of policy.
            nominal = np.asarray(policy.act(env, obs, info), dtype=np.float32)
            if nominal.shape != (2,) or not np.isfinite(nominal).all():
                raise ValueError("Controller must return two finite normalized actions")
            nominal = np.clip(nominal, env.action_space.low, env.action_space.high)
            residual = (intervention.residual_at(len(transitions), support)
                        if intervention is not None else np.zeros(2, dtype=np.float32))
            command = nominal + residual
            applied = np.clip(command, env.action_space.low, env.action_space.high)
            obs, env_reward, terminated, truncated, info = env.step(applied)
            tracker.update(obs, info, terminated, truncated)
            transitions.append(Transition(
                vector(nominal), vector(residual), vector(command), vector(applied),
                vector(applied - nominal), float(env_reward), dict(info),
            ))
            samples.append(sample(obs, info))

        if policy.fingerprint() != self.policy_id:
            raise RuntimeError("Controller parameters changed during collection")
        outcome = tracker.outcome.metrics()
        task_score = race_score(tracker.outcome, self.task) if tracker.done else None
        if not tracker.done:
            outcome.update(status="censored", censored=True)
        rollout = Rollout(
            self.history.next_id(), self.policy_id, self.track_id, seed, self.dt,
            self.observation.preview_m, self.task.lap_time_limit_s, self.environment_spec,
            tuple(samples), tuple(transitions), outcome, task_score,
            reference.rollout_id if reference is not None else None,
            intervention, support, step_limit=step_limit,
        )
        if reference is not None:
            rollout = replace(rollout, prefix_matched=matching_prefix(
                reference, rollout, intervention.start_step))
        # Keep failures and prefix mismatches, counting every completed rollout.
        self.history.append(rollout)
        return rollout
