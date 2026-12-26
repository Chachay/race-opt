"""A deterministic neural feedback controller, randomly initialized from scratch."""

import hashlib
import json
import math

import numpy as np
import torch
from torch import nn

from agents.common.observation import ObservationConfig, canonical_observation


class FeedbackPolicy(nn.Module):
    """Same actor architecture as the PPO baseline, with no exploration inside it.

    The separate collector applies temporary residuals to the clipped nominal
    action. No critic, privileged dynamics, or imitation targets are used here.
    """

    def __init__(self, observation=ObservationConfig(), *, seed=0):
        super().__init__()
        self.observation_config = observation
        # Construct and initialize without changing the caller's global RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.network = nn.Sequential(
                nn.Linear(observation.size, 64), nn.Tanh(),
                nn.Linear(64, 64), nn.Tanh(),
                nn.Linear(64, 2),
            )
            for layer, gain in zip((self.network[0], self.network[2], self.network[4]),
                                   (math.sqrt(2), math.sqrt(2), 0.01)):
                nn.init.orthogonal_(layer.weight, gain=gain)
                nn.init.zeros_(layer.bias)

    @classmethod
    def from_ppo(cls, model, observation=ObservationConfig()):
        """Copy the matching SB3 actor for a fixed-policy diagnostic only.

        No value network or PPO learning state is imported. Do not use this
        path in experiments that claim random initialization/from scratch.
        """
        from stable_baselines3.common.torch_layers import FlattenExtractor

        source = model.policy
        if (source.squash_output or model.use_sde or
                not isinstance(source.features_extractor, FlattenExtractor) or
                model.observation_space.shape != (observation.size,) or
                model.action_space.shape != (2,) or
                not np.allclose(model.action_space.low, -1.0) or
                not np.allclose(model.action_space.high, 1.0)):
            raise ValueError("Incompatible PPO actor or feature/action contract")
        layers = source.mlp_extractor.policy_net
        if (len(layers) != 4 or not isinstance(layers[0], nn.Linear) or
                not isinstance(layers[1], nn.Tanh) or not isinstance(layers[2], nn.Linear) or
                not isinstance(layers[3], nn.Tanh) or not isinstance(source.action_net, nn.Linear)):
            raise ValueError("Expected the baseline's 64/64 Tanh actor")
        result = cls(observation)
        for target, src in zip((result.network[0], result.network[2], result.network[4]),
                               (layers[0], layers[2], source.action_net)):
            target.load_state_dict(src.state_dict())
        return result

    def forward(self, features):
        """Unbounded network mean, before action clipping."""
        return self.network(features)

    def reset(self, env):
        """Stateless feedback: no recurrent state to reset."""

    def act(self, env, obs, info):
        features = canonical_observation(env.track_view(), obs, self.observation_config)
        with torch.inference_mode():
            parameter = next(self.parameters())
            action = self(torch.as_tensor(features, dtype=parameter.dtype,
                                          device=parameter.device)).cpu().numpy()
        return np.clip(action, env.action_space.low, env.action_space.high)

    def fingerprint(self):
        """Identify the observation schema and exact parameters, not the seed."""
        digest = hashlib.sha256()
        digest.update(json.dumps({"architecture": "mlp_64_64_tanh_linear_v1",
                                  "preview_m": self.observation_config.preview_m},
                                 sort_keys=True).encode())
        for name, tensor in self.state_dict().items():
            array = tensor.detach().cpu().contiguous().numpy()
            digest.update(name.encode())
            digest.update(str(array.dtype).encode())
            digest.update(str(array.shape).encode())
            digest.update(array.tobytes())
        return digest.hexdigest()
