"""Collect and seed replay with physical histories, without imitation updates."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from agents.common.observation import ObservationConfig
from agents.common.outcome import TaskConfig
from agents.common.run import make_env, metadata, sha256, write_json
from agents.common.training_env import OneLapTrainingEnv


def collect(output, steps, n_envs, seed, task, observation):
    from agents.pure_pursuit.agent import PurePursuitAgent, PurePursuitConfig

    if steps <= 0 or n_envs <= 0 or steps % n_envs:
        raise ValueError("History steps must be positive and divisible by n_envs")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    lanes, outcomes = [], []
    for rank in range(n_envs):
        raw = make_env(task)
        env = OneLapTrainingEnv(raw, observation, task)
        rng = np.random.default_rng(seed + rank)
        rows = []
        try:
            spec = metadata(raw)
            while len(rows) < steps // n_envs:
                speed = float(rng.uniform(1.45, 1.85))
                agent = PurePursuitAgent(PurePursuitConfig(
                    lookahead_m=.433, steer_gain=1.19, target_speed=speed, speed_kp=.86))
                obs, info = env.reset(seed=seed + rank + len(rows)*n_envs)
                agent.reset(raw)
                while len(rows) < steps // n_envs:
                    action = np.clip(agent.act(raw, env._raw_obs, info),
                                     env.action_space.low, env.action_space.high)
                    nxt, reward, done, truncated, info = env.step(action)
                    rows.append((obs.copy(), action.copy(), nxt.copy(), reward, done, truncated))
                    obs = nxt
                    if done or truncated:
                        outcomes.append(dict(lane=rank, target_speed=speed, **info["race_outcome"]))
                        break
            # A collection cutoff is not a task terminal. Preserve bootstrap,
            # but prevent n-step sampling across the subsequent online reset.
            if not rows[-1][4] and not rows[-1][5]:
                rows[-1] = (*rows[-1][:4], True, True)
            lanes.append(rows)
        finally:
            env.close()
    names = ("obs", "actions", "next_obs", "rewards", "dones", "timeouts")
    arrays = {name: np.stack([np.asarray([r[i] for r in lane]) for lane in lanes], axis=1)
              for i, name in enumerate(names)}
    np.savez_compressed(output / "history.npz", **arrays)
    manifest = dict(source="pure-pursuit", steps=steps, n_envs=n_envs, seed=seed,
                    task=asdict(task), observation=asdict(observation),
                    track_sha256=spec["track_sha256"], dt=spec["dt"],
                    environment=spec["environment"], reward="one_lap_progress_and_time_v1",
                    history_sha256=sha256(output / "history.npz"), outcomes=outcomes,
                    completed_laps=sum(o["complete"] for o in outcomes))
    write_json(output / "manifest.json", manifest)
    print(f"History: {steps} transitions, {manifest['completed_laps']} complete laps", flush=True)
    if not manifest["completed_laps"]:
        raise RuntimeError("No completed laps in generated history")


def seed_replay(model, path, config):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    # Compare JSON-compatible values: dataclass tuples become lists on disk.
    normalized_config = json.loads(json.dumps(config, allow_nan=False))
    for key in ("task", "observation", "track_sha256", "dt", "environment", "reward"):
        if manifest[key] != normalized_config[key]:
            raise ValueError(f"History mismatch: {key}")
    if sha256(path / "history.npz") != manifest["history_sha256"]:
        raise ValueError("History hash mismatch")
    rb = model.replay_buffer
    if manifest["n_envs"] != rb.n_envs or rb.size():
        raise ValueError("History requires matching n_envs and an empty replay buffer")
    with np.load(path / "history.npz", allow_pickle=False) as a:
        rows = manifest["steps"] // rb.n_envs
        if not 0 < rows < rb.buffer_size:
            raise ValueError("History must fit in replay with space for online data")
        for key in ("obs", "actions", "next_obs", "rewards", "dones", "timeouts"):
            if a[key].shape[:2] != (rows, rb.n_envs) or not np.isfinite(a[key]).all():
                raise ValueError(f"Invalid history array: {key}")
        if not a["dones"][-1].all():
            raise ValueError("History must end at a terminal or collection cutoff in every lane")
        for i in range(rows):
            rb.add(a["obs"][i], a["next_obs"][i],
                   model.policy.scale_action(a["actions"][i]), a["rewards"][i],
                   a["dones"][i], [{"TimeLimit.truncated": bool(x)} for x in a["timeouts"][i]])
    print(f"Seeded replay with {manifest['steps']} transitions", flush=True)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lap-limit", type=float, default=30.0)
    a = p.parse_args()
    collect(a.output, a.steps, a.n_envs, a.seed, TaskConfig(a.lap_limit), ObservationConfig())


if __name__ == "__main__":
    main()
