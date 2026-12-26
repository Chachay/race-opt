"""Scalar-free race outcomes shared by training and deployment."""

from dataclasses import dataclass, field
from statistics import mean, median, pstdev
import math

import numpy as np


@dataclass(frozen=True)
class TaskConfig:
    lap_time_limit_s: float = 30.0

    def __post_init__(self):
        if not math.isfinite(self.lap_time_limit_s) or self.lap_time_limit_s <= 0:
            raise ValueError("lap_time_limit_s must be finite and positive")


def check_track(track):
    if not track.close:
        raise ValueError("The lap task requires a closed track")
    # The current simulator terminates at a fixed absolute lateral error of .14 m.
    if not all(math.isclose(float(w), 0.14, rel_tol=0.0, abs_tol=1e-8)
               for w in (track.width_left, track.width_right)):
        raise ValueError("Track widths must match the simulator's fixed 0.14 m limit")


def center_margin(track, obs, info):
    if "track_error" in info:
        error = float(info["track_error"])
    else:
        # On reset, progress is public and corresponds to the start projection.
        x, y, _, _, _, _, progress = np.asarray(obs, dtype=np.float64)
        c = track.sample_center(np.asarray([progress * track.L]))
        error = float((x - c["x"][0]) * c["nx"][0] + (y - c["y"][0]) * c["ny"][0])
    return min(float(track.width_left) - error, float(track.width_right) + error)


@dataclass
class RaceOutcome:
    requested_laps: int
    lap_times: list[float] = field(default_factory=list)
    status: str = "running"
    failure_event: str | None = None
    steps: int = 0
    elapsed_s: float = 0.0
    progress: float = 0.0
    valid_progress: float = 0.0
    min_margin_m: float = math.inf
    env_terminated: bool = False
    env_truncated: bool = False

    def metrics(self):
        times = self.lap_times
        return {
            "requested_laps": self.requested_laps,
            "completed_laps": len(times),
            "complete": self.status == "complete",
            "status": self.status,
            "dnf": self.status == "failure",
            "timeout": self.status == "timeout",
            "failure_event": self.failure_event,
            "lap_times": list(times),
            "best_lap_time": min(times) if times else None,
            "mean_lap_time": mean(times) if times else None,
            "median_lap_time": median(times) if times else None,
            "lap_time_std": pstdev(times) if times else None,
            "steps": self.steps,
            "elapsed_s": self.elapsed_s,
            "progress": self.progress,
            "valid_progress": self.valid_progress,
            "min_margin_m": self.min_margin_m,
            "env_terminated": self.env_terminated,
            "env_truncated": self.env_truncated,
        }


class LapTracker:
    """One reset, any positive number of consecutive laps, per-lap deadline."""

    def __init__(self, track, obs, info, requested_laps=1, config=TaskConfig()):
        check_track(track)
        if not isinstance(requested_laps, int) or requested_laps < 1:
            raise ValueError("requested_laps must be a positive integer")
        self.track, self.config = track, config
        progress = float(info["progress"])
        if not math.isclose(progress, 0.0, abs_tol=1e-6) or info.get("lap", 0) != 0:
            raise ValueError("This lap task expects a start-line reset")
        self.outcome = RaceOutcome(requested_laps, progress=progress)
        self.outcome.min_margin_m = center_margin(track, obs, info)
        self.start_time = self.last_cross_time = float(info["time"])

    @property
    def done(self):
        return self.outcome.status != "running"

    def update(self, obs, info, terminated, truncated):
        if self.done:
            raise RuntimeError("Cannot advance a finished lap task")
        o = self.outcome
        o.steps += 1
        now = float(info["time"])
        o.elapsed_s = now - self.start_time
        o.progress = float(info["progress"])
        o.env_terminated = bool(terminated)
        o.env_truncated = bool(truncated)
        margin = center_margin(self.track, obs, info)
        o.min_margin_m = min(o.min_margin_m, margin)
        # Failure wins over a crossing on the same simulator step.
        if info.get("fail_event") or terminated or margin < 0.0:
            o.status = "failure"
            o.failure_event = info.get("fail_event") or ("off_track" if margin < 0 else "terminated")
            return o

        deadline = self.last_cross_time + self.config.lap_time_limit_s
        tol = 1e-9
        if info.get("lap_complete"):
            cross = float(info["lap_cross_time"])
            if cross <= deadline + tol:
                o.lap_times.append(cross - self.last_cross_time)
                self.last_cross_time = cross
                o.valid_progress = float(np.clip(o.progress, len(o.lap_times), o.requested_laps))
                if len(o.lap_times) == o.requested_laps:
                    o.status = "complete"
                    return o
                deadline = cross + self.config.lap_time_limit_s
            else:
                o.status = "timeout"
                return o
        elif now <= deadline + tol:
            # Last valid progress, not maximum progress; reverse motion loses credit.
            o.valid_progress = float(np.clip(o.progress, 0.0, o.requested_laps))

        if truncated or now >= deadline - tol:
            o.status = "timeout"
        return o
