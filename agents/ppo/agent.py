"""Exploration-free deployment through the existing race-opt agent interface."""

from agents.common.observation import ObservationConfig, canonical_observation


class PPOAgent:
    def __init__(self, model, observation=ObservationConfig()):
        self.model = model
        self.observation_config = observation

    def reset(self, env):
        pass

    def act(self, env, obs, info):
        features = canonical_observation(env.track_view(), obs, self.observation_config)
        action, _ = self.model.predict(features, deterministic=True)
        return action
