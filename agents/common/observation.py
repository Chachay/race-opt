"""SE(2)-invariant controller observations from the public race-opt API."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObservationConfig:
    # Metres along the centreline, not predicted future car positions.
    preview_m: tuple[float, ...] = (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0)

    def __post_init__(self):
        distances = tuple(float(d) for d in self.preview_m)
        if not distances or not np.all(np.isfinite(distances)):
            raise ValueError("preview_m must contain finite distances")
        if distances[0] != 0.0 or any(b <= a for a, b in zip(distances, distances[1:])):
            raise ValueError("preview_m must start at zero and strictly increase")
        object.__setattr__(self, "preview_m", distances)

    @property
    def size(self):
        return 3 + 2 * len(self.preview_m)


def canonical_observation(track, obs, config=ObservationConfig()):
    """Body velocities and flattened body-relative centreline points."""
    x, y, yaw, vx, vy, yaw_rate, progress = np.asarray(obs, dtype=np.float64)
    s = progress * track.L + np.asarray(config.preview_m)
    if not track.close:
        s = np.clip(s, 0.0, track.L)
    center = track.sample_center(s)
    dx, dy = center["x"] - x, center["y"] - y
    c, sn = np.cos(yaw), np.sin(yaw)
    points = np.column_stack((c * dx + sn * dy, -sn * dx + c * dy))
    return np.concatenate(([vx, vy, yaw_rate], points.ravel())).astype(np.float32)
