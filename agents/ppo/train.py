"""Train ordinary SB3 PPO from scratch, or evaluate a saved frozen policy."""

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys

from agents.common.evaluation import evaluate
from agents.common.observation import ObservationConfig
from agents.common.outcome import TaskConfig
from agents.common.training_env import OneLapTrainingEnv
from agents.ppo.agent import PPOAgent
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


def train(args):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import BaseCallback

    if args.steps <= 0 or args.n_steps < 2 or args.steps % args.n_steps:
        raise ValueError("--steps must be a positive multiple of --n-steps (exact budget)")
    if args.batch_size < 2 or args.n_steps % args.batch_size:
        raise ValueError("--batch-size must divide --n-steps and be at least 2")
    if not 0 < args.gamma <= 1:
        raise ValueError("--gamma must be in (0, 1]")
    if args.seed < 0 or args.threads < 1:
        raise ValueError("seed must be nonnegative and threads positive")
    torch.set_num_threads(args.threads)
    observation = ObservationConfig()
    task = TaskConfig(args.lap_limit)
    run = Path(args.output)
    run.mkdir(parents=True, exist_ok=False)
    raw = make_env(task)
    hyperparams = dict(
        learning_rate=args.learning_rate, n_steps=args.n_steps,
        batch_size=args.batch_size, n_epochs=10, gamma=args.gamma,
        gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
        vf_coef=0.5, max_grad_norm=0.5, use_sde=False,
    )
    config = {
        **metadata(raw), "algorithm": "SB3 PPO", "seed": args.seed,
        "observation": asdict(observation), "task": asdict(task),
        "policy": {"net_arch": {"pi": [64, 64], "vf": [64, 64]},
                   "activation": "Tanh"},
        "hyperparams": hyperparams, "requested_training_steps": args.steps,
        "device": args.device, "reward": "one_lap_progress_and_time_v1",
        "initial_conditions": "default reset",
    }
    write_json(run / "config.json", config)
    class ActionStdLogger(BaseCallback):
        """Record the actual learned diagonal Gaussian scale, without sampling."""
        def __init__(self, stream):
            super().__init__()
            self.stream = stream

        def record(self, event):
            std = self.model.policy.log_std.detach().exp().cpu().tolist()
            self.stream.write(json.dumps({
                "event": event, "training_steps": self.model.num_timesteps,
                "sigma": dict(zip(raw.ACT_SCHEMA, std)),
            }, allow_nan=False) + "\n")
            self.stream.flush()

        def _on_rollout_start(self):
            self.record("rollout_start")

        def _on_step(self):
            return True

        def _on_training_end(self):
            self.record("training_end")

    with (run / "train.jsonl").open("w") as log, (run / "policy_std.jsonl").open("w") as std_log:
        adapter = OneLapTrainingEnv(raw, observation, task,
                                    on_transition=lambda item: log.write(json.dumps(item, allow_nan=False) + "\n"))
        env = Monitor(adapter, filename=str(run / "ppo"))
        try:
            model = PPO(
                "MlpPolicy", env, seed=args.seed, device=args.device, verbose=1,
                policy_kwargs=dict(net_arch=config["policy"]["net_arch"], activation_fn=torch.nn.Tanh),
                **hyperparams,
            )
            model.learn(total_timesteps=args.steps, callback=ActionStdLogger(std_log))
            if model.num_timesteps != args.steps or adapter.total_steps != args.steps:
                raise RuntimeError("Physical interaction count does not match the declared budget")
            model.save(str(run / "model"))
            summary = {
                "training_steps": adapter.total_steps,
                "training_physical_time_s": adapter.total_steps * raw.dt,
                "episodes_started": adapter.episodes,
                "checkpoint_sha256": sha256(run / "model.zip"),
                "device_used": str(model.device),
            }
            write_json(run / "summary.json", summary)
            print(json.dumps(summary, indent=2))
        finally:
            env.close()


def deploy(args):
    from stable_baselines3 import PPO

    run = Path(args.run)
    config = json.loads((run / "config.json").read_text())
    if config["schema_version"] != SCHEMA_VERSION or config["algorithm"] != "SB3 PPO":
        raise ValueError("Unsupported saved policy configuration")
    checkpoint = run / "model.zip"
    digest = sha256(checkpoint)
    if digest != json.loads((run / "summary.json").read_text())["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash does not match training summary")
    if args.laps < 1 or args.seed < 0:
        raise ValueError("laps must be positive and seed nonnegative")
    observation = ObservationConfig(**config["observation"])
    task = TaskConfig(**config["task"])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    raw = make_env(task, args.laps)
    try:
        model = PPO.load(str(checkpoint), device=args.device)
        agent = PPOAgent(model, observation)
        with (output / "deploy.jsonl").open("w") as log:
            result = evaluate(raw, agent, laps=args.laps, seed=args.seed, config=task,
                              observation=observation, on_transition=lambda item: log.write(json.dumps(item, allow_nan=False) + "\n"))
        result.update({
            "checkpoint_sha256": digest, "algorithm": config["algorithm"],
            "observation": config["observation"], "task": config["task"],
            "training_steps": config["requested_training_steps"],
            "total_interaction_steps_including_this_deploy": config["requested_training_steps"] + result["steps"],
            "evaluation_environment": metadata(raw),
        })
        write_json(output / "metrics.json", result)
        print(json.dumps(result, indent=2))
    finally:
        raw.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--output", required=True)
    tr.add_argument("--steps", type=int, default=20480)
    tr.add_argument("--n-steps", type=int, default=1024)
    tr.add_argument("--batch-size", type=int, default=64)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--lap-limit", type=float, default=30.0)
    tr.add_argument("--gamma", type=float, default=1.0)
    tr.add_argument("--learning-rate", type=float, default=3e-4)
    tr.add_argument("--device", default="cpu")
    tr.add_argument("--threads", type=int, default=1)
    de = sub.add_parser("deploy")
    de.add_argument("--run", required=True)
    de.add_argument("--output", required=True)
    de.add_argument("--laps", type=int, default=1)
    de.add_argument("--seed", type=int, default=0)
    de.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.mode == "train":
        train(args)
    else:
        deploy(args)


if __name__ == "__main__":
    main()
