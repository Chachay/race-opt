"""Gymnasium training adapter, independent of the choice of learning algorithm."""

import gymnasium as gym
import numpy as np

from .observation import ObservationConfig, canonical_observation
from .outcome import LapTracker, TaskConfig, check_track
from .reward import race_score


class OneLapTrainingEnv(gym.Wrapper):
    def __init__(self, env, observation=ObservationConfig(), task=TaskConfig(),
                 on_transition=None, return_transition=False):
        super().__init__(env)
        self.observation_config = observation
        self.task_config = task
        self.on_transition = on_transition
        self.return_transition = return_transition
        check_track(env.track_view())
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(observation.size,), dtype=np.float32
        )
        self.tracker = None
        self.total_steps = 0
        self.episodes = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.tracker = LapTracker(self.env.track_view(), obs, info, 1, self.task_config)
        self._score = race_score(self.tracker.outcome, self.task_config)
        self._raw_obs = np.array(obs, copy=True)
        self._canonical_obs = canonical_observation(self.env.track_view(), obs, self.observation_config)
        self.episodes += 1
        return self._canonical_obs.copy(), info

    def step(self, action):
        if self.tracker is None or self.tracker.done:
            raise RuntimeError("Reset required before stepping")
        command = np.asarray(action, dtype=np.float32)
        applied = np.clip(command, self.action_space.low, self.action_space.high)
        obs, original_reward, terminated, truncated, info = self.env.step(applied)
        outcome = self.tracker.update(obs, info, terminated, truncated)
        score = race_score(outcome, self.task_config)
        reward = score - self._score
        self._score = score
        self.total_steps += 1
        features = canonical_observation(self.env.track_view(), obs, self.observation_config)
        info = dict(info)
        info.update(environment_reward=float(original_reward), task_score=score,
                    race_outcome=outcome.metrics())
        if self.on_transition is not None or self.return_transition:
            transition = {
                "step": self.total_steps, "episode": self.episodes,
                "obs": self._raw_obs.tolist(), "canonical_obs": self._canonical_obs.tolist(),
                "command": command.tolist(), "applied_action": applied.tolist(),
                "next_obs": np.asarray(obs).tolist(), "next_canonical_obs": features.tolist(),
                "reward": reward, "info": dict(info),
            }
            if self.on_transition is not None:
                self.on_transition(transition)
            if self.return_transition:
                info["_training_transition"] = transition
        self._raw_obs = np.array(obs, copy=True)
        self._canonical_obs = features.copy()
        # The declared deadline is part of the finite-task objective, so no
        # time-limit bootstrapping from a state beyond the task's horizon.
        return features, float(reward), self.tracker.done, False, info
