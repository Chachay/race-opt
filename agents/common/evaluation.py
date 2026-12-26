"""Deterministic deployment evaluator; also accepts existing reset/act agents."""

import numpy as np

from .observation import ObservationConfig, canonical_observation
from .outcome import LapTracker, TaskConfig


def evaluate(env, agent, *, laps=1, seed=0, config=TaskConfig(),
             observation=ObservationConfig(), on_transition=None):
    """Evaluate a frozen agent once, without resetting between laps.

    Optional callback receives the raw, applied-action transition for logging.
    The caller owns the environment. A time limit is enforced per lap.
    """
    obs, info = env.reset(seed=seed)
    tracker = LapTracker(env.track_view(), obs, info, laps, config)
    agent.reset(env)
    original_reward = 0.0
    while not tracker.done:
        old_obs = np.array(obs, copy=True)
        command = np.asarray(agent.act(env, obs, info), dtype=np.float32)
        applied = np.clip(command, env.action_space.low, env.action_space.high)
        obs, reward, terminated, truncated, info = env.step(applied)
        outcome = tracker.update(obs, info, terminated, truncated)
        original_reward += float(reward)
        if on_transition is not None:
            on_transition({
                "obs": old_obs.tolist(), "command": command.tolist(),
                "canonical_obs": canonical_observation(env.track_view(), old_obs, observation).tolist(),
                "next_canonical_obs": canonical_observation(env.track_view(), obs, observation).tolist(),
                "applied_action": applied.tolist(), "next_obs": np.asarray(obs).tolist(),
                "environment_reward": float(reward), "info": dict(info),
                "outcome": outcome.metrics(),
            })
    return {**tracker.outcome.metrics(), "seed": seed, "environment_reward": original_reward}
