"""Shared learning-run metadata, checkpoint hashes and environment factory."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys

from envs.race_env import RacingEnvBase


ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = 1


def git_value(*args):
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), *args], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def metadata(env):
    import torch
    return {
        "schema_version": SCHEMA_VERSION,
        "git_commit": git_value("rev-parse", "HEAD"),
        "git_branch": git_value("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": git_value("status", "--porcelain", "--untracked-files=no"),
        "python": sys.version,
        "platform": platform.platform(),
        "versions": {name: version(name) for name in (
            "numpy", "scipy", "pandas", "gymnasium", "stable-baselines3", "torch"
        )},
        "torch_threads": torch.get_num_threads(),
        "environment": env.get_env_spec(),
        "track": "default",
        "track_sha256": sha256(ROOT / "core" / "params" / "track.json"),
        "dt": env.dt,
        "environment_time_limit_s": env.max_episode_time,
    }


def make_env(task, laps=1):
    # The shared tracker applies the interpolated per-lap deadline.
    # Leave one additional control step to avoid competing simulator timeouts.
    return RacingEnvBase(dt=0.05, enable_record=False,
                         max_episode_time=laps * task.lap_time_limit_s + 0.05)
